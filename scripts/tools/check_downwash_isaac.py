"""Compare MARLHoverEnv._downwash_reward() with the formula it replaced, on live simulator states.

The downwash reward moved to rewards/downwash.py (commit da17763), where it works on rotation matrices; before, the
hover env computed it inline from quaternions. tests/test_downwash.py checks the two agree on random poses on the CPU;
this checks them on states the simulator actually produces, with random actions, and prints the largest difference.

    python scripts/tools/check_downwash_isaac.py --num_envs 64 --steps 300
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Compare the hover downwash reward with the formula it replaced.")
parser.add_argument("--task", default="Isaac-castor-s500-px4-payload-decentralized-hovering-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym
import torch

import MARL_mav_carry_ext.tasks  # noqa: F401

from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils import parse_env_cfg


def original(u):
    """MARLHoverEnv._downwash_reward as of c1c76f2, with self -> u."""
    n_env, n_d, dev = u.num_envs, u._num_drones, u.device
    load_length_x = torch.tensor([[0.275, 0, 0]] * n_env, device=dev)
    load_length_y = torch.tensor([[0, 0.275, 0]] * n_env, device=dev)
    x_len_payload_env = quat_apply(u.load_orientation, load_length_x)
    y_len_payload_env = quat_apply(u.load_orientation, load_length_y)
    edge_payload_x = u.load_position + x_len_payload_env
    edge_payload_y = u.load_position + y_len_payload_env
    plane_vec1 = edge_payload_x - u.load_position
    plane_vec2 = edge_payload_y - u.load_position
    normal = torch.linalg.cross(plane_vec1, plane_vec2)
    d = torch.sum(normal * u.load_position, dim=-1).unsqueeze(-1).unsqueeze(-1)
    thrust_directions = quat_apply(
        u.drone_orientations.view(-1, 4), torch.tensor([[0, 0, 1.0]] * n_env * n_d, device=dev)
    ).view(n_env, n_d, 3)
    numerator = d - torch.sum(normal.unsqueeze(1) * u.drone_positions, dim=-1, keepdim=True)
    denominator = torch.sum(normal.unsqueeze(1) * thrust_directions, dim=-1, keepdim=True) + 1e-6
    t = numerator / denominator
    line_point_proj = u.drone_positions + t * thrust_directions
    line_dist = torch.norm(line_point_proj - u.load_position.unsqueeze(1), dim=-1)
    return 1 - torch.exp(-torch.min(line_dist, dim=-1).values * 3)


env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
env = gym.make(args.task, cfg=env_cfg)
env.reset(seed=0)
u = env.unwrapped
gen = torch.Generator(device=u.device).manual_seed(0)
worst, values = 0.0, []
for k in range(args.steps):
    actions = {
        a: 0.5 * (2 * torch.rand(u.num_envs, u.action_spaces[a].shape[0], device=u.device, generator=gen) - 1)
        for a in u.cfg.possible_agents
    }
    env.step(actions)
    new, old = u._downwash_reward(), original(u)
    worst = max(worst, (new - old).abs().max().item())
    values.append(old)
    if k % 100 == 0:
        print(f"[DOWNWASH] step {k}: max |new - old| so far {worst:.2e}")
v = torch.cat(values)
print(
    f"[DOWNWASH] result: {args.steps} steps x {u.num_envs} envs = {v.numel()} values; max |new - old| = {worst:.2e}; "
    f"reward range {v.min().item():.4f} .. {v.max().item():.4f}, mean {v.mean().item():.4f}, "
    f"under 0.5: {(v < 0.5).float().mean().item() * 100:.1f}%; any NaN: {bool(torch.isnan(v).any())}"
)
env.close()
app.close()
