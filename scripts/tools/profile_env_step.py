"""Time each part of one environment step, without learning, with a CUDA sync around every part.

Prints the plain step rate first, then the same steps with each part timed on its own (the syncs slow the step
down a little, so the parts add up to slightly more than the plain step). ``--cprofile 1`` adds a Python profile of
30 steps, sorted by own time, which is how the per-substep ``get_coms()`` CPU copy was found.

    python scripts/tools/profile_env_step.py --num_envs 2048
"""

import argparse
import ast
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Time each part of one environment step.")
parser.add_argument("--task", default="Isaac-castor-s500-px4-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--debug_vis", type=int, default=-1, help="-1 keeps the config's setting, 0 off, 1 on")
parser.add_argument(
    "--set",
    nargs="*",
    default=[],
    metavar="NAME=VALUE",
    help="env config fields to set first, e.g. cache_com_offsets=False (Python literals)",
)
parser.add_argument("--cprofile", type=int, default=0, help="1 adds a cProfile of 30 steps")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import collections
import cProfile
import gymnasium as gym
import io
import pstats
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
if args.debug_vis >= 0:
    cfg.debug_vis = bool(args.debug_vis)
for item in args.set:
    name, value = item.split("=", 1)
    if not hasattr(cfg, name):
        raise SystemExit(f"env config has no field {name!r}")
    setattr(cfg, name, ast.literal_eval(value))
env = gym.make(args.task, cfg=cfg)
env.reset(seed=0)
u = env.unwrapped
print(
    "[PROF]"
    f" task={args.task} num_envs={u.num_envs} set={args.set} debug_vis={u.cfg.debug_vis} decimation={u.cfg.decimation} "
    f"physics_dt={u.physics_dt:.5f} control_mode={getattr(u.cfg, 'control_mode', '?')}",
    flush=True,
)


def random_actions():
    return {
        a: 0.3 * (2 * torch.rand(u.num_envs, u.action_spaces[a].shape[0], device=u.device) - 1)
        for a in u.cfg.possible_agents
    }


for _ in range(20):
    env.step(random_actions())
actions = [random_actions() for _ in range(args.steps)]
torch.cuda.synchronize()

start = time.perf_counter()
for a in actions:
    env.step(a)
torch.cuda.synchronize()
plain = (time.perf_counter() - start) / args.steps
print(
    f"[PROF] plain env.step: {plain * 1e3:.1f} ms/step = {1 / plain:.1f} steps/s ="
    f" {u.num_envs / plain:,.0f} env-steps/s",
    flush=True,
)

total = collections.defaultdict(float)
calls = collections.defaultdict(int)
originals = []


def timed(obj, name, label):
    """Replace obj.name with a copy that syncs CUDA and adds its run time to total[label]."""
    function = getattr(obj, name)

    def wrapper(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = function(*a, **k)
        torch.cuda.synchronize()
        total[label] += time.perf_counter() - t
        calls[label] += 1
        return result

    setattr(obj, name, wrapper)
    originals.append((obj, name, function))


for obj, name, label in [
    (u, "_pre_physics_step", "pre_physics (policy actions)"),
    (u, "_apply_action", "apply_action (RAPTOR / flight stack)"),
    (u.scene, "write_data_to_sim", "scene.write_data_to_sim"),
    (u.sim, "step", "sim.step (PhysX)"),
    (u.sim, "render", "sim.render"),
    (u.scene, "update", "scene.update"),
    (u, "_get_dones", "get_dones"),
    (u, "_get_rewards", "get_rewards"),
    (u, "_reset_idx", "reset_idx"),
    (u, "_get_observations", "get_observations"),
]:
    timed(obj, name, label)

torch.cuda.synchronize()
start = time.perf_counter()
for a in actions:
    env.step(a)
torch.cuda.synchronize()
synced = (time.perf_counter() - start) / args.steps
print(f"[PROF] synced env.step: {synced * 1e3:.1f} ms/step", flush=True)
for label, seconds in sorted(total.items(), key=lambda kv: -kv[1]):
    print(
        f"[PROF]   {label:<38} {seconds / args.steps * 1e3:7.2f} ms/step  ({calls[label] / args.steps:.1f} calls/step)",
        flush=True,
    )
print(
    f"[PROF]   {'(rest of env.step)':<38} {(synced - sum(total.values()) / args.steps) * 1e3:7.2f} ms/step", flush=True
)
for obj, name, function in originals:
    setattr(obj, name, function)

if args.cprofile:
    profile = cProfile.Profile()
    profile.enable()
    for a in actions[:30]:
        env.step(a)
    torch.cuda.synchronize()
    profile.disable()
    text = io.StringIO()
    pstats.Stats(profile, stream=text).sort_stats("tottime").print_stats(22)
    for line in text.getvalue().splitlines():
        if line.strip():
            print("[CPROF] " + line[:200], flush=True)
env.close()
app.close()
