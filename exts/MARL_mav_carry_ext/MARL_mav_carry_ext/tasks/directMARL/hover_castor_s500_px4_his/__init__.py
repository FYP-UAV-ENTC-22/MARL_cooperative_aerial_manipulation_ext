# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
The S500 + PX4 hover task with the teammate's training recipe (his runs 13 and 14, Oct 2026), for reproducing them:
his agent yaml as his run saved it, and his env settings (3072 envs, no action clamp). The environment itself is
Isaac-castor-s500-px4-payload-decentralized-hovering-v0's.

His agent yaml is written for skrl 1.4.x (the team fork FYP-UAV-ENTC-22/skrl at 296eb1c, version 1.4.3): there the
policy's `input: STATES` is each drone's own observation. Under skrl >= 2.0 STATES is the global state, so train this
task with skrl 1.4.3 on PYTHONPATH (SKRL_PATH=~/marl_runs/skrl_143 for scripts/skrl/train_resumable.sh).
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-castor-s500-px4-payload-decentralized-hovering-his-v0",
    entry_point="MARL_mav_carry_ext.tasks.directMARL.hover.marl_hover_env:MARLHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.marl_hover_castor_s500_px4_his_env_cfg:MARLHoverCastorS500Px4HisEnvCfg",
        "skrl_mappo_cfg_entry_point": f"{agents.__name__}:skrl_mappo_his_cfg.yaml",
    },
)
