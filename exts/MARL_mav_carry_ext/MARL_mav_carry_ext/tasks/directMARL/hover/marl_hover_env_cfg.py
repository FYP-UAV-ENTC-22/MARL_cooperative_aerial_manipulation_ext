# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import math

from MARL_mav_carry_ext.assets import FLYCRANE_CFG
from MARL_mav_carry_ext.vehicle import DroneVariationCfg, FlightStackCfg

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass


@configclass
class EventCfg:
    """Events for the hovering task.

    Resetting states on resets, disturbances, etc.
    """

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.5, 1.5),
                "roll": (-0, 0),
                "pitch": (-0, 0),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )

    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["load_link"]),
            "mass_distribution_params": (1.4, 1.4),  # range of mass to randomize,
            "operation": "abs",
        },
    )

    # reset_base = EventTerm(
    #     func=mdp.reset_root_state_uniform,
    #     mode="reset",
    #     params={
    #         "pose_range": {
    #             "x": (0.0, 0.0),
    #             "y": (0.0, 0.0),
    #             "z": (1.5, 1.5),
    #             "roll": (-0, 0),
    #             "pitch": (-0, 0),
    #             "yaw": (0.0, 0.0),
    #         },
    #         "velocity_range": {
    #             "x": (-0.0, 0.0),
    #             "y": (-0.0, 0.0),
    #             "z": (-0.0, 0.0),
    #             "roll": (-0.0, 0.0),
    #             "pitch": (-0.0, 0.0),
    #             "yaw": (-0.0, 0.0),
    #         },
    #     },
    # )

    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )


@configclass
class MARLHoverEnvCfg(DirectMARLEnvCfg):
    # control mode
    control_mode = "raptor"  # raptor, ACCBR or geometric
    # env
    decimation = 6  # high-level policy at 50 Hz
    episode_length_s = 20

    # history of observations
    partial_obs = True  # if only local observations are used
    history_len = 3

    possible_agents = ["falcon1", "falcon2", "falcon3"]
    num_drones = len(possible_agents)
    if control_mode == "geometric":
        action_dim_geo = 12
        action_spaces = {"falcon1": action_dim_geo, "falcon2": action_dim_geo, "falcon3": action_dim_geo}
        obs_dim_geo = 87
        observation_spaces = {"falcon1": obs_dim_geo, "falcon2": obs_dim_geo, "falcon3": obs_dim_geo}
        state_space = 84
    elif control_mode == "ACCBR":
        action_dim_accbr = 5
        action_spaces = {"falcon1": action_dim_accbr, "falcon2": action_dim_accbr, "falcon3": action_dim_accbr}
        if partial_obs:
            obs_dim_accbr = 45 * history_len
        else:
            obs_dim_accbr = 87
        observation_spaces = {"falcon1": obs_dim_accbr, "falcon2": obs_dim_accbr, "falcon3": obs_dim_accbr}
        state_space = 84
    elif control_mode == "raptor":
        # The policy nudges an absolute position setpoint; the velocity feedforward is the
        # derivative of that same increment, so it needs no outputs of its own.
        action_dim_raptor = 3
        action_spaces = {"falcon1": action_dim_raptor, "falcon2": action_dim_raptor, "falcon3": action_dim_raptor}
        if partial_obs:
            obs_dim_raptor = 45 * history_len
        else:
            obs_dim_raptor = 87
        observation_spaces = {"falcon1": obs_dim_raptor, "falcon2": obs_dim_raptor, "falcon3": obs_dim_raptor}
        state_space = 84

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.0033333333333333335,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.8066),
    )
    # robot
    robot_cfg: ArticulationCfg = FLYCRANE_CFG.replace(prim_path="/World/envs/env_.*/flycrane")
    robot_cfg.spawn.activate_contact_sensors = True

    # contact sensors
    contact_forces = ContactSensorCfg(
        prim_path="/World/envs/env_.*/flycrane/.*", update_period=0.0, history_length=3, debug_vis=False
    )
    sensor_cfg = SceneEntityCfg("contact_forces", body_names=".*")
    contact_sensor_threshold = 0.1

    # falcon CoM names
    falcon_names = "Falcon.*_base_link_inertia"
    # rotor names
    falcon_rotor_names = "Falcon.*_rotor_.*"
    # payload name
    payload_name = "load_odometry_sensor_link"
    # rope name and termination terms
    rope_name = "rope_.*_link"
    # The cable body at the drone end, for a cable made of several bodies. None: the same as rope_name.
    rope_top_name: str | None = None
    cable_angle_limits_drone = 0.0  # cos(angle) limits
    cable_angle_limits_payload = -math.sqrt(2) / 2  # cos(angle) limits
    cable_collision_threshold = 0.2
    cable_collision_num_points = 10
    drone_collision_threshold = 0.6
    # The reward is penalised while two drones are closer than drone_separation_soft_limit, growing linearly up to the
    # full weight at drone_collision_threshold, where the episode ends. 0: off.
    drone_separation_soft_limit = 2.0  # m
    drone_separation_penalty_weight = 0.0
    bounding_box_threshold = 5.0
    # A limit on how fast a drone itself may fly, as opposed to its setpoint. Above drone_speed_soft_limit the
    # reward is penalised, growing up to the limit; above drone_speed_limit the episode ends. None: no limit.
    drone_speed_limit: float | None = None  # m/s
    drone_speed_soft_limit = 0.0  # m/s
    drone_speed_penalty_weight = 0.0
    # End an episode whose bodies move faster than anything in flight: a simulation that has started to diverge is
    # reset before it produces non-finite numbers, which would poison every environment through the policy update.
    max_body_speed: float | None = None  # m/s
    goal_achieved_range = 0.3
    goal_achieved_ori_range = 0.4

    # low level control
    low_level_decimation: int = 3  # RAPTOR at 100 Hz, its native training rate
    max_thrust_pp = 6.25  # N

    # motor model (RAPTOR mode). The defaults are the Falcon's.
    motor_thrust_coeff = 1.562522e-06  # N s^2/rad^2
    motor_torque_coeff = 3.4375484e-08  # N m s^2/rad^2
    motor_time_constant = 0.033  # s
    rotor_directions = (1.0, -1.0, 1.0, -1.0)  # sign of each rotor's yaw torque on the body
    initial_rotor_speed: float | None = None  # rad/s at reset; None = the Falcon's measured hover speeds
    thrust_scale_range = (1.0, 1.0)  # per-drone thrust scale, resampled every episode
    linear_drag = (0.0, 0.0, 0.0)  # N/(m/s) on each drone, body frame

    # Prismatic joints that set each cable's length, on assets that have them. Every episode each cable
    # gets its own offset from the nominal length, drawn from the range.
    cable_length_joint_names: str | None = None
    cable_length_offset_range = (0.0, 0.0)  # m

    # RAPTOR the way PX4's mc_raptor runs it: called every low_level_decimation physics steps, its recurrent
    # state advancing only every raptor_native_every-th call (PX4: IMU_GYRO_RATEMAX // 100). None: one plain
    # evaluation per call, which is right when the call rate is RAPTOR's native 100 Hz.
    raptor_native_every: int | None = None
    # Motor lag drawn per environment every episode; None keeps motor_time_constant.
    motor_time_constant_range: tuple[float, float] | None = None

    # Cables that can go slack: the prismatic joint of each telescoping cable (0 at full length, negative
    # when shorter). An episode ends when a cable stays more than cable_slack_tolerance short for
    # cable_slack_time; a cable pulling less than cable_tension_ref is penalised in the reward.
    cable_slide_joint_names: str | None = None
    cable_slack_tolerance = 0.03  # m
    cable_slack_time = 0.2  # s
    slack_penalty_weight = 0.0
    cable_tension_ref = 0.5  # N

    # What the policy sees of its own drone: noise per sample, and a delay drawn per environment every
    # episode, in policy steps, on the whole observation frame.
    drone_pos_noise_std = 0.0  # m
    drone_rot_noise_std = 0.0  # rad
    drone_lin_vel_noise_std = 0.0  # m/s
    drone_ang_vel_noise_std = 0.0  # rad/s
    obs_delay_steps_range = (0, 0)

    # What the policy sees of the payload (the critic always sees the truth).
    payload_obs_delay_steps = 0  # policy steps
    payload_pos_noise_std = 0.0  # m
    payload_rot_noise_std = 0.0  # rad

    # The point on each drone that the task calls its position, for the policy, RAPTOR, rewards and terminations
    # alike: "com" is the body's centre of mass, "origin" the body frame's origin, which is the point PX4 estimates
    # and RAPTOR flies on the aircraft.
    drone_point: str = "com"
    # PX4's estimator, the DDS and Wi-Fi links and the ESCs between the simulated bodies and the two controllers
    # (vehicle/flight_stack.py). None: RAPTOR and the policy are given the true state, with the noise and delay
    # configured above for the policy.
    flight_stack: FlightStackCfg | None = None
    # Teams of unequal drones: each drone's mass, inertia, thrust and motor lag (vehicle/drone_variation.py), on top of
    # thrust_scale_range and the mass events. None: every drone is the asset's. Needs motor_time_constant_range.
    drone_variation: DroneVariationCfg | None = None

    # RAPTOR setpoint generation
    setpoint_step_scale = 0.05  # m per high-level tick -> 2.5 m/s of authority at 50 Hz
    # Upper bound on how fast a setpoint may move. The policy's actions are unbounded, so without it
    # setpoint_step_scale is only the speed at unit action. None: no bound.
    setpoint_max_speed: float | None = None  # m/s
    # Clamp every action component to [-action_clip, action_clip] before it is used (setpoints and the smoothness
    # reward). The Gaussian policy itself is unbounded: with setpoint_max_speed and no clip, a policy can grow its
    # actions far past unit size, after which it can only pick a direction at full speed, never slow down or stop.
    # None: no clamp.
    action_clip: float | None = None
    # Read the bodies' centre-of-mass offsets once instead of after every physics step (MARLHoverEnv.
    # _keep_com_offsets_cached). Only a speed switch: results are identical either way; turn it off if an event
    # randomizes centres of mass.
    cache_com_offsets: bool = True
    # Run the flight stack, RAPTOR and the motor models of each physics step as one CUDA graph (MARLHoverEnv.
    # _raptor_core, common/cuda_graph.py). Their hundreds of small kernels cost ~16 ms per policy step in launches
    # alone; the results are the same, the random draws come from a different stream. CUDA devices only.
    raptor_cuda_graph: bool = False
    # Anti-windup only: caps how far the setpoint can run ahead of a drone that cannot keep
    # up. It must stay well ABOVE RAPTOR's 0.5 m error clip -- a leash tighter than the clip
    # binds during normal tracking and drags the setpoint along behind a drifting drone,
    # destroying the absolute position reference it exists to provide.
    setpoint_leash = 1.5
    # Rotor speed range the normalised motor command maps onto. Must match RotorMotor.
    raptor_omega_min = 150.0
    raptor_omega_max = 2800.0
    # RAPTOR emits [front-right, back-right, back-left, front-left]. Entry j gives which of
    # those four outputs drives Falcon rotor body j, so the remap is a plain gather. Derive
    # it with
    #   scripts/MARL_mav_carry/testing_scripts/raptor_single_drone.py --check-rotor-order
    raptor_rotor_permutation = (3, 0, 1, 2)  # measured: slots are FL, FR, BR, BL
    # RAPTOR was trained on X-configuration quadrotors, whose arms sit at +-45 deg from the
    # body x axis. If the Falcon is a plus airframe (arms along +-x, +-y) its roll and pitch
    # axes are rotated 45 deg from what RAPTOR assumes, and feeding it the raw body frame
    # makes it pitch when it means to roll. This rotates the frame RAPTOR sees about body z
    # to compensate. Harmless to apply: drone yaw is a free DOF here, since a single cable
    # transmits no yaw torque. Derived by --check-rotor-order; 0.0 for a true X airframe.
    raptor_yaw_offset_deg = 0.0

    # rewards
    pos_track_weight = 1.5
    ori_track_weight = 1.5
    action_smoothness_weight = 0.5  # now penalises setpoint jerk, i.e. trajectory smoothness
    force_penalty_weight = 0.5
    downwash_rew_weight = 0.5
    # Holding still at the goal: a bonus of weight * exp(-(payload position error / gate)^2) * exp(-mean drone
    # speed / speed scale). The other terms barely see a small oscillation of the drones under a payload that is
    # already at its goal; this one pays for a calm hover there and nothing on the way. 0: off.
    # The scales are set from the flight-stack task's policy at step 75,000, late in its episodes (median payload
    # error 0.084 m, median mean drone speed 0.17 m/s): it collects about 30% of the bonus, so there is a slope to
    # climb. Tighter scales (0.10 m, 0.05 m/s) gave it under 5%.
    hold_still_weight = 0.0
    hold_still_goal_gate = 0.20  # m
    hold_still_speed_scale = 0.15  # m/s

    # goal terms
    goal_range = {
        "pos_x": (-1.0, 1.0),
        "pos_y": (-1.0, 1.0),
        "pos_z": (0.5, 1.5),
        "roll": (-math.pi / 4, math.pi / 4),
        "pitch": (-math.pi / 4, math.pi / 4),
        "yaw": (-math.pi, math.pi),
    }
    range_curriculum_steps = 7500
    # The goal moves to a new random pose once per episode, at a time drawn from this range (s into the episode), so the
    # policy also flies from one goal to the next and not only from the level spawn pose. (0, 0): never.
    goal_change_time_range: tuple[float, float] = (0.0, 0.0)

    make_quat_unique_command = False
    # goal_object_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
    #     prim_path="/Visuals/goal_marker",
    #     markers={
    #         "goal": sim_utils.SphereCfg(
    #             radius=0.0335,
    #             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 1.0)),
    #         ),
    #     },
    # )

    # debug visualization
    debug_vis: bool = True
    if debug_vis:
        marker_cfg_goal = FRAME_MARKER_CFG.copy()
        marker_cfg_goal.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg_goal.prim_path = "/Visuals/Command/goal_pose"

        marker_cfg_body = FRAME_MARKER_CFG.copy()
        marker_cfg_body.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg_body.prim_path = "/Visuals/Command/body_pose"

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=8.0, replicate_physics=True)

    events = EventCfg()
