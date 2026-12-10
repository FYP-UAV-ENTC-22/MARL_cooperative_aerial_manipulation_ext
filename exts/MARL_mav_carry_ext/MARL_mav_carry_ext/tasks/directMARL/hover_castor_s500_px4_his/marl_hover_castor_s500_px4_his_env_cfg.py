# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The S500 + PX4 hover task as the teammate trained it in his runs 13 and 14 (Oct 2026).

His saved env configs (run13_env.yaml, run14_env.yaml) match MARLHoverCastorS500Px4EnvCfg except for:

* 3072 envs;
* no action clamp: his code had no action_clip, so the policy's unbounded actions were used as they came;
* no hold-still bonus in run 13; run 14 adds weight 0.5 with a 0.2 m goal gate and a 0.15 m/s speed scale.

The speed switches stay at their defaults (COM offsets cached, flight stack eager): neither existed in his code, and
the COM cache gives identical results.
"""

from MARL_mav_carry_ext.tasks.directMARL.hover_castor_s500_px4.marl_hover_castor_s500_px4_env_cfg import (
    MARLHoverCastorS500Px4EnvCfg,
)

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass


@configclass
class MARLHoverCastorS500Px4HisEnvCfg(MARLHoverCastorS500Px4EnvCfg):
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=3072, env_spacing=8.0, replicate_physics=True)

    action_clip = None

    # run 13 (phase 1) has no bonus; run 14 (phase 2) sets hold_still_weight 0.5 with these scales
    hold_still_weight = 0.0
    hold_still_goal_gate = 0.2  # m
    hold_still_speed_scale = 0.15  # m/s

    cache_com_offsets = True
    raptor_cuda_graph = False
