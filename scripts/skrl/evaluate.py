"""Evaluate a trained skrl checkpoint of a DirectMARL task: tracking metrics over whole episodes, and optionally a
video of environment 0 with the errors written on every frame.

Every agent acts with the mean of its Gaussian policy, as it would on the aircraft. ``--stochastic`` samples from the
Gaussian instead, as in training, which shows how much of the training curve was the exploration noise.

Run from the repository root with the skrl the agent configs need (see the README) on PYTHONPATH, e.g.

    python scripts/skrl/evaluate.py --headless --task Isaac-castor-s500-px4-payload-decentralized-hovering-v0 \
        --checkpoint logs/skrl/<experiment>/<run>/checkpoints/best_agent.pt --num_envs 1024

    python scripts/skrl/evaluate.py --headless --task ... --checkpoint ... --num_envs 1 --episodes 4 --video

The summary goes to <run>/eval/<checkpoint>_<mode>_<num_envs>envs.json, and the video next to it as .mp4.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate a skrl checkpoint: tracking metrics and an optional video.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the agent checkpoint (.pt).")
parser.add_argument("--algorithm", type=str, default="MAPPO", choices=["IPPO", "MAPPO"], help="Agent config to use.")
parser.add_argument("--num_envs", type=int, default=1024, help="Number of environments to simulate.")
parser.add_argument("--episodes", type=int, default=2, help="Run for this many episode lengths.")
parser.add_argument("--steps", type=int, default=None, help="Run exactly this many steps instead (quick checks).")
parser.add_argument("--seed", type=int, default=7, help="Environment seed (keep it apart from the training seed).")
parser.add_argument("--stochastic", action="store_true", help="Sample actions as in training instead of the mean.")
parser.add_argument("--settle_s", type=float, default=5.0, help="Steady state: the last this-many s of an episode.")
parser.add_argument("--reach_m", type=float, default=0.1, help="Payload position error that counts as arrived.")
parser.add_argument("--video", action="store_true", help="Record environment 0 for the whole run.")
parser.add_argument("--resolution", type=int, nargs=2, default=[1920, 1080], help="Video width and height.")
parser.add_argument("--camera_eye", type=float, nargs=3, default=[7.0, -7.0, 4.0], help="Camera, from env 0 origin.")
parser.add_argument("--camera_lookat", type=float, nargs=3, default=[0.0, 0.0, 2.4], help="Camera target.")
parser.add_argument("--goal_marker_scale", type=float, default=0.3, help="Size of the goal axes in the video.")
parser.add_argument(
    "--hide_prims",
    type=str,
    nargs="*",
    # created at import time by tasks/managerbased/hover/mdp/rewards.py and never moved from the world origin
    default=["/Visuals/payload_pos", "/Visuals/payload_orientation"],
    help="Prims to hide in the video.",
)
parser.add_argument("--out_dir", type=str, default=None, help="Defaults to <run>/eval.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import json
import math
import numpy as np
import os
import shutil
import subprocess
import torch

import cv2
import omni.usd
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from pxr import UsdGeom
from skrl.utils.runner.torch import Runner

import MARL_mav_carry_ext.tasks  # noqa: F401

from isaaclab.envs import ViewerCfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

# The termination flags MARLHoverEnv._get_dones() leaves on the environment; missing ones are skipped.
TERMINATION_FLAGS = (
    "cable_slack",
    "drone_overspeed",
    "falcon_fly_low",
    "payload_fly_low",
    "illegal_contact",
    "angle_limit_drone",
    "angle_limit_load",
    "cable_collision",
    "drone_collision",
    "body_pos_outside",
)


def stats(x: torch.Tensor, scale: float = 1.0) -> dict:
    """Mean, median, 90th percentile and maximum of a 1-D tensor, or None for each when it is empty."""
    if x.numel() == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None, "max": None}
    x = x.float() * scale
    return {
        "count": x.numel(),
        "mean": x.mean().item(),
        "median": x.median().item(),
        "p90": torch.quantile(x, 0.9).item(),
        "max": x.max().item(),
    }


class VideoWriter:
    """Pipe RGB frames to ffmpeg as H.264, which plays everywhere (browsers, phones, slides)."""

    def __init__(self, path: str, width: int, height: int, fps: int):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("--video needs ffmpeg on PATH")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium"]
        command += ["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.size = (height, width)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != self.size:
            frame = cv2.resize(frame, (self.size[1], self.size[0]))
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()


def draw_text(frame: np.ndarray, lines: list[str], corner: str) -> None:
    """Write lines of white text on a dark box in the top-left or bottom-left corner of an RGB frame."""
    font, scale, thickness, pad = cv2.FONT_HERSHEY_SIMPLEX, frame.shape[0] / 1400, max(1, frame.shape[0] // 540), 12
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    line_h = max(h for _, h in sizes) + pad
    box_w, box_h = max(w for w, _ in sizes) + 2 * pad, line_h * len(lines) + pad
    x0, y0 = 20, 20 if corner == "top" else frame.shape[0] - box_h - 20
    region = frame[y0 : y0 + box_h, x0 : x0 + box_w]
    region[:] = (region * 0.35).astype(frame.dtype)
    for i, line in enumerate(lines):
        y = y0 + pad + line_h * (i + 1) - pad // 2 - 4
        cv2.putText(frame, line, (x0 + pad, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main():
    algorithm = args_cli.algorithm.lower()
    checkpoint = os.path.abspath(args_cli.checkpoint)
    mode = "stochastic" if args_cli.stochastic else "deterministic"
    out_dir = args_cli.out_dir or os.path.join(os.path.dirname(os.path.dirname(checkpoint)), "eval")
    os.makedirs(out_dir, exist_ok=True)
    name = f"{os.path.splitext(os.path.basename(checkpoint))[0]}_{mode}_{args_cli.num_envs}envs"

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    if args_cli.video:
        env_cfg.viewer = ViewerCfg(
            eye=tuple(args_cli.camera_eye),
            lookat=tuple(args_cli.camera_lookat),
            resolution=tuple(args_cli.resolution),
            origin_type="env",
            env_index=0,
        )
        # The goal and payload axes are the same size by default; make the goal's stand out.
        if getattr(env_cfg, "debug_vis", False) and hasattr(env_cfg, "marker_cfg_goal"):
            env_cfg.marker_cfg_goal.markers["frame"].scale = (args_cli.goal_marker_scale,) * 3

    experiment_cfg = load_cfg_from_registry(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
    experiment_cfg["seed"] = args_cli.seed
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    base = env.unwrapped
    if args_cli.video:
        stage = omni.usd.get_context().get_stage()
        for prim_path in args_cli.hide_prims:
            prim = stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
    env = SkrlVecEnvWrapper(env, ml_framework="torch")
    runner = Runner(env, experiment_cfg)
    agent = runner.agent
    print(f"[INFO] Loading checkpoint {checkpoint}")
    agent.load(checkpoint)
    agent.enable_training_mode(False, apply_to_models=True)

    agents = list(env.possible_agents)
    n, device = base.num_envs, base.device
    max_len = int(base.max_episode_length)
    total_steps = args_cli.steps or args_cli.episodes * max_len
    settle_steps = max(1, int(round(args_cli.settle_s / base.step_dt)))
    flags = [f for f in TERMINATION_FLAGS if hasattr(base, f)]
    print(f"[INFO] {mode} actions, {n} envs, {total_steps} steps of {base.step_dt:.3f} s, agents {agents}")

    video = None
    if args_cli.video:
        video_path = os.path.join(out_dir, f"{name}.mp4")
        video = VideoWriter(video_path, *args_cli.resolution, fps=round(1.0 / base.step_dt))
        banner, banner_steps, video_episode = "", 0, 1

    with torch.inference_mode():
        ep_return = torch.zeros(n, device=device)
        ep_len = torch.zeros(n, dtype=torch.long, device=device)  # noqa: SIM113 (one counter per env)
        reach_step = torch.full((n,), -1, dtype=torch.long, device=device)
        # the last settle_steps errors of each episode, written round-robin
        pos_ring = torch.zeros(n, settle_steps, device=device)
        ori_ring = torch.zeros(n, settle_steps, device=device)
        # how hard the drones are thrown about, where the task exposes them: their rotation rate (mean square over the
        # drones) and the speed their setpoints are commanded at
        falcons = getattr(base, "_falcon_idx", None)
        setpoint = getattr(base, "setpoint", None)
        rate_ring = torch.zeros(n, settle_steps, device=device)
        speed_ring = torch.zeros(n, settle_steps, device=device)
        finished = {
            k: []
            for k in (
                "return",
                "length",
                "terminated",
                "settled_pos",
                "settled_ori",
                "final_pos",
                "final_ori",
                "reach_step",
                "reasons",
                "settled_rate",
                "settled_speed",
            )
        }
        envs = torch.arange(n, device=device)

        observations, _ = env.reset()
        states = env.state()
        for step in range(total_steps):
            actions, outputs = agent.act(observations, states, timestep=step, timesteps=total_steps)
            if not args_cli.stochastic:
                actions = {uid: outputs[uid]["mean_actions"] for uid in agents}
            observations, rewards, terminated, truncated, _ = env.step(actions)
            states = env.state()

            term = torch.stack([terminated[uid].view(-1) for uid in agents]).any(dim=0)
            trunc = torch.stack([truncated[uid].view(-1) for uid in agents]).any(dim=0) & ~term
            # metrics are computed in _get_dones, before the reset: on a done step they describe the episode's end
            pos_err = base.metrics["position_error"].clone()
            ori_err = base.metrics["orientation_error"].clone()

            ep_return += torch.stack([rewards[uid].view(-1) for uid in agents]).mean(dim=0)
            ep_len += 1
            video_t = ep_len[0].item() * base.step_dt if video is not None else 0.0
            pos_ring[envs, ep_len % settle_steps] = pos_err
            ori_ring[envs, ep_len % settle_steps] = ori_err
            if falcons is not None:
                drone_rate = base.robot.data.body_ang_vel_w[:, falcons].norm(dim=-1)  # (envs, drones), rad/s
                rate_ring[envs, ep_len % settle_steps] = drone_rate.pow(2).mean(dim=-1)
            if setpoint is not None:
                speed_ring[envs, ep_len % settle_steps] = setpoint.velocity.norm(dim=-1).mean(dim=-1)
            reach_step = torch.where((reach_step < 0) & (pos_err < args_cli.reach_m), ep_len, reach_step)

            reasons = torch.zeros(n, dtype=torch.long, device=device)
            for bit, flag in enumerate(flags):
                reasons |= getattr(base, flag).view(-1).long() << bit
            done = term | trunc
            if done.any():
                ids = done.nonzero().view(-1)
                valid = ep_len[ids].clamp(max=settle_steps).float()
                finished["return"].append(ep_return[ids])
                finished["length"].append(ep_len[ids])
                finished["terminated"].append(term[ids])
                finished["settled_pos"].append(pos_ring[ids].sum(dim=1) / valid)
                finished["settled_ori"].append(ori_ring[ids].sum(dim=1) / valid)
                finished["final_pos"].append(pos_err[ids])
                finished["final_ori"].append(ori_err[ids])
                finished["reach_step"].append(reach_step[ids])
                finished["reasons"].append(torch.where(term[ids], reasons[ids], torch.zeros_like(reasons[ids])))
                finished["settled_rate"].append((rate_ring[ids].sum(dim=1) / valid).sqrt())
                finished["settled_speed"].append(speed_ring[ids].sum(dim=1) / valid)
                ep_return[ids], ep_len[ids], reach_step[ids] = 0.0, 0, -1
                pos_ring[ids], ori_ring[ids], rate_ring[ids], speed_ring[ids] = 0.0, 0.0, 0.0, 0.0

            if video is not None:
                frame = np.array(base.render(), dtype=np.uint8, copy=True)
                if done[0]:
                    if term[0]:
                        why = [f for bit, f in enumerate(flags) if reasons[0] >> bit & 1]
                        banner = f"episode ended early: {', '.join(why) or 'terminated'}"
                    else:
                        banner = "time limit reached: new goal"
                    banner_steps = round(1.5 / base.step_dt)
                top = [
                    f"Trained MAPPO policy, {mode} actions   episode {video_episode}   t = {video_t:5.2f} s",
                    f"payload position error {pos_err[0].item():.3f} m",
                    f"payload orientation error {math.degrees(ori_err[0].item()):.0f} deg",
                ]
                if falcons is not None:
                    top.append(f"drone rotation rate {drone_rate[0].mean().item():.2f} rad/s (mean of the drones)")
                if banner_steps > 0:
                    top.append(banner)
                    banner_steps -= 1
                draw_text(frame, top, "top")
                draw_text(frame, ["large axes: goal pose of the payload    small axes: payload pose"], "bottom")
                video.write(frame)
                if done[0]:
                    video_episode += 1

    if video is not None:
        video.close()
        print(f"[INFO] Video: {video_path}")
    env.close()

    if not finished["return"]:
        print("[WARN] No episode finished; run more steps (--episodes).")
        return
    f = {k: torch.cat(v) for k, v in finished.items()}
    timeout = ~f["terminated"]
    dt = base.step_dt
    reached = f["reach_step"] >= 0
    summary = {
        "task": args_cli.task,
        "checkpoint": checkpoint,
        "actions": mode,
        "seed": args_cli.seed,
        "num_envs": n,
        "steps": total_steps,
        "step_dt_s": dt,
        "settle_window_s": settle_steps * dt,
        "episodes": f["return"].numel(),
        "early_terminations": int(f["terminated"].sum()),
        "early_termination_rate": f["terminated"].float().mean().item(),
        "termination_reasons": {flag: int(((f["reasons"] >> bit) & 1).sum()) for bit, flag in enumerate(flags)},
        "episode_length_s": stats(f["length"], dt),
        "episode_return": stats(f["return"]),
        "time_limit_episodes": {
            "settled_position_error_m": stats(f["settled_pos"][timeout]),
            "settled_orientation_error_deg": stats(f["settled_ori"][timeout], 180.0 / math.pi),
            "final_position_error_m": stats(f["final_pos"][timeout]),
            "settled_position_error_below_m": {
                str(x): (f["settled_pos"][timeout] < x).float().mean().item() if timeout.any() else None
                for x in (0.05, 0.1, 0.2, 0.3)
            },
            # RMS over the window and the drones; about 0.05 rad/s for drones holding still under RAPTOR alone
            "settled_drone_rotation_rate_rms_rad_s": stats(f["settled_rate"][timeout]) if falcons is not None else None,
            "settled_setpoint_speed_m_s": stats(f["settled_speed"][timeout]) if setpoint is not None else None,
        },
        f"reached_{args_cli.reach_m}m_fraction": reached.float().mean().item(),
        f"time_to_reach_{args_cli.reach_m}m_s": stats(f["reach_step"][reached], dt),
    }
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as file:
        json.dump(summary, file, indent=2)
    print(f"[RESULT] {json.dumps(summary, indent=2)}")
    print(f"[INFO] Summary: {path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
