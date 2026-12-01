"""Check the centre-of-mass offset cache in MARLHoverEnv.

Isaac Lab 2.3 re-reads every body's centre-of-mass offsets from PhysX (``get_coms()``, which returns them on the CPU)
the first time after each physics step that ``body_com_*`` or ``body_link_*`` state is read. The offsets never change
in these tasks, so MARLHoverEnv reads them once and keeps them (``_keep_com_offsets_cached``).

This prints what one ``get_coms()`` read costs, then steps the environment with random actions, forcing resets on a
quarter of the environments every ``--reset_every`` steps, and checks at every step that the cache is armed and that
the cached offsets equal a fresh read. The last line says OK or FAILED.

    python scripts/tools/check_com_cache.py --num_envs 2048
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the centre-of-mass offset cache in MARLHoverEnv.")
parser.add_argument("--task", default="Isaac-castor-s500-px4-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--reset_every", type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg


def random_actions(u):
    return {
        a: 0.5 * (2 * torch.rand(u.num_envs, u.action_spaces[a].shape[0], device=u.device) - 1)
        for a in u.cfg.possible_agents
    }


env = gym.make(args.task, cfg=parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs))
env.reset(seed=0)
u = env.unwrapped
data = u.robot.data
view = u.robot.root_physx_view

# cost of the read the cache avoids
for _ in range(3):
    view.get_coms()
repeats = 40
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(repeats):
    view.get_coms()
torch.cuda.synchronize()
print(
    f"[COM] get_coms(): {(time.perf_counter() - start) / repeats * 1e3:.2f} ms per read for {u.num_envs} envs x "
    f"{u.robot.num_bodies} bodies, returned on {view.get_coms().device}",
    flush=True,
)

worst, resets, not_armed = 0.0, 0, 0
for k in range(args.steps):
    env.step(random_actions(u))
    if k % args.reset_every == args.reset_every // 2:
        u._reset_idx(torch.arange(0, u.num_envs, 4, device=u.device))
        resets += 1
    not_armed += int(data._body_com_pose_b.timestamp != float("inf"))
    cached = data.body_com_pose_b.clone()
    data._body_com_pose_b.timestamp = -1.0  # force a fresh read
    fresh = data.body_com_pose_b.clone()
    data._body_com_pose_b.timestamp = float("inf")
    worst = max(worst, (cached - fresh).abs().max().item())

ok = not_armed == 0 and worst == 0.0
print(
    f"[COM] {args.steps} steps x {u.num_envs} envs, {resets} forced resets: cache not armed on {not_armed} steps, "
    f"max |cached - fresh| = {worst:.3e} -> {'OK' if ok else 'FAILED'}",
    flush=True,
)
env.close()
app.close()
