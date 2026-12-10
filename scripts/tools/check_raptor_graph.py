"""Check MARLHoverEnv's CUDA graph (cfg.raptor_cuda_graph) against eager execution inside the real environment.

The env runs with the graph on and every flight-stack noise level at zero, so a physics step is deterministic.
Every ``--every`` policy steps, the next physics step is computed twice from the same state: once by calling
``_raptor_core`` eagerly, once by replaying the graph. Rotor forces, moments, drag and every state tensor the
graph keeps must match exactly. tests/test_cuda_graph.py checks the models on their own; this checks the env's
wiring (that every tensor the step reads or replaces is recorded).

    python scripts/tools/check_raptor_graph.py --num_envs 512
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the env's CUDA graph against eager execution.")
parser.add_argument("--task", default="Isaac-castor-s500-px4-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--every", type=int, default=25)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
cfg.raptor_cuda_graph = True
stack = cfg.flight_stack
for c in (stack.estimator.imu, stack.estimator.gnss):
    for name in vars(c):
        if "_std" in name:
            value = getattr(c, name)
            setattr(c, name, (0.0, 0.0) if isinstance(value, tuple) else 0.0)
stack.estimator.yaw_bias_std = 0.0
stack.dds.state_jitter_s = 0.0
stack.wifi.jitter_s, stack.wifi.late_probability = 0.0, 0.0
for name in ("pos_noise_std_xy", "pos_noise_std_z", "tilt_noise_std", "yaw_noise_std"):
    setattr(stack.payload, name, (0.0, 0.0))
stack.payload.pos_bias_std_xy = stack.payload.pos_bias_std_z = stack.payload.yaw_bias_std = 0.0

env = gym.make(args.task, cfg=cfg)
env.reset(seed=0)
u = env.unwrapped
gen = torch.Generator(device=u.device).manual_seed(0)


def actions():
    return {
        a: 0.8 * (2 * torch.rand(u.num_envs, u.action_spaces[a].shape[0], device=u.device, generator=gen) - 1)
        for a in u.cfg.possible_agents
    }


checks, worst = 0, 0.0
for k in range(args.steps):
    env.step(actions())
    graph = u._raptor_graph
    if graph is None or k % args.every:
        continue
    # one physics step from the current state, eagerly and through the graph
    saved = [t.clone() for _, _, t in graph.tracked]
    graph._restore_bindings()
    u._raptor_core()
    graph._restore_bindings()
    eager = [t.clone() for _, _, t in graph.tracked]
    for (_, _, t), s in zip(graph.tracked, saved):
        t.copy_(s)
    graph()
    torch.cuda.synchronize()
    diff = max(
        (a - t).abs().max().item() if a.is_floating_point() else float((a != t).any())
        for a, (_, _, t) in zip(eager, graph.tracked)
    )
    worst = max(worst, diff)
    checks += 1
    # put the state back, so the extra physics step does not run the flight stack ahead of the simulator
    for (_, _, t), s in zip(graph.tracked, saved):
        t.copy_(s)

assert u._raptor_graph is not None, "the graph was never captured"
print(
    f"[GRAPH] {checks} checks over {args.steps} policy steps x {u.num_envs} envs, {len(u._raptor_graph.tracked)} state"
    f" tensors: max |eager - graph| = {worst:.3e} -> {'OK' if worst == 0.0 else 'FAILED'}",
    flush=True,
)
env.close()
app.close()
