# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
The S500 + PX4 hover task with teams of unequal drones, for phase 2. The agent yaml is the "-his" task's, written for
skrl 1.4.3: train with SKRL_PATH=~/marl_runs/skrl_143.
"""

import gymnasium as gym

##
# Register Gym environments.
##

gym.register(
    id="Isaac-castor-s500-px4-payload-decentralized-hovering-hetero-v0",
    entry_point="MARL_mav_carry_ext.tasks.directMARL.hover.marl_hover_env:MARLHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.marl_hover_castor_s500_px4_hetero_env_cfg:MARLHoverCastorS500Px4HeteroEnvCfg",
        "skrl_mappo_cfg_entry_point": (
            "MARL_mav_carry_ext.tasks.directMARL.hover_castor_s500_px4_his.agents:skrl_mappo_his_cfg.yaml"
        ),
    },
)
