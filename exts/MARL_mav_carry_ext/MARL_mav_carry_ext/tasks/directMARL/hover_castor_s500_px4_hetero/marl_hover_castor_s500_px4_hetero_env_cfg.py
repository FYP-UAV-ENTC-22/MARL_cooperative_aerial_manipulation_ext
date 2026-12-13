# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The "-his" S500 + PX4 hover task with unequal drones: three quarters of the environments fly a team whose drones
differ in mass, inertia, thrust and motor lag, the rest three S500s (vehicle/drone_variation.py). Phase 2's
hold-still bonus is set on the command line, as for that task."""

from MARL_mav_carry_ext.tasks.directMARL.hover_castor_s500_px4_his.marl_hover_castor_s500_px4_his_env_cfg import (
    MARLHoverCastorS500Px4HisEnvCfg,
)
from MARL_mav_carry_ext.vehicle import DroneVariationCfg

from isaaclab.utils import configclass


@configclass
class MARLHoverCastorS500Px4HeteroEnvCfg(MARLHoverCastorS500Px4HisEnvCfg):
    drone_variation: DroneVariationCfg | None = DroneVariationCfg()
