"""Break one physics substep of the RAPTOR control path (``_compute_raptor_thrusts``) into its parts.

Each part is wrapped with CUDA syncs and timed over ``--steps`` environment steps; the table gives the time per
substep, per environment step, and how often each part is called per substep. Parts the task does not have (for
example the flight-stack model in tasks without it) are skipped.

    python scripts/tools/profile_raptor_substep.py --num_envs 2048
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Time the parts of one RAPTOR physics substep.")
parser.add_argument("--task", default="Isaac-castor-s500-px4-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--steps", type=int, default=40)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import collections
import gymnasium as gym
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg

env = gym.make(args.task, cfg=parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs))
env.reset(seed=0)
u = env.unwrapped


def random_actions():
    return {
        a: 0.3 * (2 * torch.rand(u.num_envs, u.action_spaces[a].shape[0], device=u.device) - 1)
        for a in u.cfg.possible_agents
    }


for _ in range(15):
    env.step(random_actions())

total = collections.defaultdict(float)
calls = collections.defaultdict(int)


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


timed(u, "_compute_raptor_thrusts", "TOTAL _compute_raptor_thrusts")
timed(u, "_read_drone_state", "_read_drone_state")
stack = getattr(u, "stack", None)
if stack is not None:
    for name in ("step", "raptor_inputs", "esc"):
        if hasattr(stack, name):
            timed(stack, name, f"stack.{name}")
    for part in ("estimator", "payload_estimator", "link", "links"):
        if hasattr(getattr(stack, part, None), "step"):
            timed(getattr(stack, part), "step", f"stack.{part}.step")
timed(u.raptor, "step_px4" if u.cfg.raptor_native_every is not None else "__call__", "RAPTOR network")
motor_models = u.motor_models.values() if isinstance(u.motor_models, dict) else u.motor_models
for model in motor_models:
    timed(model, "get_motor_thrusts_moments", "motor models (all drones)")
timed(u, "_apply_rotor_wrench", "_apply_rotor_wrench")
print(f"[PROF] flight stack: {type(stack).__name__ if stack is not None else None}", flush=True)

for _ in range(args.steps):
    env.step(random_actions())
substeps = args.steps * u.cfg.decimation
for label, seconds in sorted(total.items(), key=lambda kv: -kv[1]):
    print(
        f"[PROF] {label:<36} {seconds / substeps * 1e3:6.2f} ms/substep  {seconds / args.steps * 1e3:6.1f} ms/step  "
        f"({calls[label] / substeps:.2f} calls/substep)",
        flush=True,
    )
env.close()
app.close()
