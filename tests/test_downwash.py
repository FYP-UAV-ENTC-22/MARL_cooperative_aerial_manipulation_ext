"""Checks of the downwash reward (rewards/downwash.py) without Isaac Sim.

    .venv/bin/python -m pytest -q tests/test_downwash.py

The package itself cannot be imported here (its __init__ registers the tasks, which needs Isaac Sim), so the
sub-package is loaded under a stub parent, as in test_flight_stack.py.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import torch

_root = Path(__file__).resolve().parents[1] / "exts/MARL_mav_carry_ext/MARL_mav_carry_ext"
_stub = types.ModuleType("MARL_mav_carry_ext")
_stub.__path__ = [str(_root)]
sys.modules.setdefault("MARL_mav_carry_ext", _stub)

from MARL_mav_carry_ext.rewards import downwash_reward  # noqa: E402

# What MARLHoverEnv._downwash_reward passes: the old plane normal was 0.275^2 times the unit one.
HOVER_EPS = 1e-6 / (0.275 * 0.275)


# Quaternions are (w, x, y, z), as in Isaac Lab and capture_policy_trace.py. Both helpers are copied from
# isaaclab.utils.math (Isaac Lab 2.3.0) so the reference below runs exactly what the environment used to.
def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def original_downwash_reward(load_position, load_orientation, drone_positions, drone_orientations):
    """MARLHoverEnv._downwash_reward before the move to rewards/downwash.py, with `self.` turned into arguments."""
    num_envs, num_drones = drone_positions.shape[:2]
    load_length_x = torch.tensor([[0.275, 0, 0]] * num_envs)
    load_length_y = torch.tensor([[0, 0.275, 0]] * num_envs)
    # Plane equation for the payload
    x_len_payload_env = quat_apply(load_orientation, load_length_x)
    y_len_payload_env = quat_apply(load_orientation, load_length_y)
    edge_payload_x = load_position + x_len_payload_env
    edge_payload_y = load_position + y_len_payload_env
    plane_vec1 = edge_payload_x - load_position
    plane_vec2 = edge_payload_y - load_position
    normal = torch.linalg.cross(plane_vec1, plane_vec2)
    d = torch.sum(normal * load_position, dim=-1).unsqueeze(-1).unsqueeze(-1)  # Shape (num_envs, 1, 1)

    # Line equations for each drone's thrust direction
    thrust_directions = quat_apply(
        drone_orientations.view(-1, 4),
        torch.tensor([[0, 0, 1.0]] * num_envs * num_drones),
    ).view(num_envs, num_drones, 3)

    # Calculate intersection points with the plane
    # t = (d - normal * drone_pos) / (normal * thrust_direction)
    numerator = d - torch.sum(normal.unsqueeze(1) * drone_positions, dim=-1, keepdim=True)
    denominator = (
        torch.sum(normal.unsqueeze(1) * thrust_directions, dim=-1, keepdim=True) + 1e-6
    )  # Avoid division by zero
    t = numerator / denominator

    # Intersection points on the plane for each drone
    line_point_proj = drone_positions + t * thrust_directions  # Shape (num_envs, num_drones, 3)

    # Calculate distance between intersection points and payload position
    line_dist = torch.norm(
        line_point_proj - load_position.unsqueeze(1), dim=-1
    )  # Shape (num_envs, num_drones)
    # Reward: penalize based on distance from the intersection point to the payload position
    scaling_factor = 3
    reward_downwash = 1 - torch.exp(
        -torch.min(line_dist, dim=-1).values * scaling_factor
    )  # Min distance from the payload
    return reward_downwash


def _random_poses(generator: torch.Generator, num_envs: int, num_drones: int, tilt: float | None):
    """Payload and drones somewhere above the ground, drones above the payload as on the rig.

    tilt=None gives uniformly random orientations; a number gives orientations near level, about that many
    radians of tilt per axis, which is where the reward varies most.
    """

    def quats(*shape):
        if tilt is None:
            q = torch.randn(*shape, 4, generator=generator)
        else:
            q = torch.cat((torch.ones(*shape, 1), 0.5 * tilt * torch.randn(*shape, 3, generator=generator)), dim=-1)
        return q / q.norm(dim=-1, keepdim=True)

    low, high = torch.tensor([-2.0, -2.0, 0.2]), torch.tensor([2.0, 2.0, 2.0])
    payload_position = low + (high - low) * torch.rand(num_envs, 3, generator=generator)
    low, high = torch.tensor([-1.5, -1.5, 0.3]), torch.tensor([1.5, 1.5, 1.5])
    drone_positions = payload_position.unsqueeze(1) + low + (high - low) * torch.rand(
        num_envs, num_drones, 3, generator=generator
    )
    return payload_position, quats(num_envs), drone_positions, quats(num_envs, num_drones)


def _level(num_envs: int, num_drones: int = 1):
    return torch.eye(3).repeat(num_envs, 1, 1), torch.eye(3).repeat(num_envs, num_drones, 1, 1)


def test_matches_original():
    """The quaternion formula the environment used to run and the matrix one it runs now agree on random poses."""
    generator = torch.Generator().manual_seed(0)
    for tilt in (None, 0.3):
        payload_position, payload_quat, drone_positions, drone_quats = _random_poses(generator, 4096, 3, tilt)
        payload_rotation, drone_rotations = matrix_from_quat(payload_quat), matrix_from_quat(drone_quats)

        # The premise of the move: column 2 of the (body-to-world) matrix is quat_apply(q, z).
        z = torch.tensor([0.0, 0.0, 1.0])
        assert torch.allclose(payload_rotation[..., :, 2], quat_apply(payload_quat, z.expand(4096, 3)), atol=1e-6)
        assert torch.allclose(drone_rotations[..., :, 2], quat_apply(drone_quats, z.expand(4096, 3, 3)), atol=1e-6)

        expected = original_downwash_reward(payload_position, payload_quat, drone_positions, drone_quats)
        actual = downwash_reward(payload_position, payload_rotation, drone_positions, drone_rotations, eps=HOVER_EPS)
        assert actual.shape == (4096,)
        # Not only a comparison of saturated values: enough of the batch has the wash within 0.23 m of the centre,
        # where the reward is steep (89 and 171 of 4096 with this seed).
        assert (expected < 0.5).sum() >= 50, (tilt, (expected < 0.5).sum())
        # float32 throughout, as in the simulator. The largest gap (6.7e-6) is a drone whose thrust line is almost
        # parallel to the payload plane; against a float64 evaluation both versions are within 4e-6 there.
        error = (actual - expected).abs().max().item()
        assert error < 1e-5, (tilt, error)
        print(f"matches the original formula, tilt {tilt}: max difference {error:.1e}")


def test_level_drone_over_centre():
    """A level drone straight above the payload centre blows onto it: reward ~0."""
    payload_position = torch.tensor([[1.0, -2.0, 0.5]])
    drone_positions = torch.tensor([[[1.0, -2.0, 1.7]]])
    payload_rotation, drone_rotations = _level(1)
    reward = downwash_reward(payload_position, payload_rotation, drone_positions, drone_rotations)
    assert reward.item() < 1e-5, reward.item()


def test_level_drone_far_to_the_side():
    """A level drone 10 m to the side blows on the ground beside it: reward ~1."""
    payload_position = torch.tensor([[1.0, -2.0, 0.5]])
    drone_positions = torch.tensor([[[11.0, -2.0, 1.7]]])
    payload_rotation, drone_rotations = _level(1)
    reward = downwash_reward(payload_position, payload_rotation, drone_positions, drone_rotations)
    assert reward.item() > 1.0 - 1e-5, reward.item()


def test_tilted_drone():
    """A drone h above a level payload, rolled by theta.

    Rolled by theta about x, the body z-axis is (0, -sin, cos) and the wash runs the other way, down and towards +y.
    From height h it travels h / cos along that line and comes down h tan(theta) from the point below the drone, so:

        drone over the centre:              distance h tan(theta),  reward 1 - exp(-3 h tan(theta))
                                            h = 1.2, theta = 30 deg: 0.6928 m, reward 0.8749
        drone moved h tan(theta) towards -y: the wash lands on the centre, reward 0
    """
    h, theta = 1.2, math.radians(30.0)
    c, s = math.cos(theta), math.sin(theta)
    roll = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    payload_position = torch.tensor([[0.4, 0.3, 0.6], [0.4, 0.3, 0.6]])
    drone_positions = payload_position.unsqueeze(1) + torch.tensor([[[0.0, 0.0, h]], [[0.0, -h * math.tan(theta), h]]])
    payload_rotation = torch.eye(3).repeat(2, 1, 1)
    drone_rotations = roll.repeat(2, 1, 1, 1)

    reward = downwash_reward(payload_position, payload_rotation, drone_positions, drone_rotations)
    assert abs(h * math.tan(theta) - 0.6928) < 1e-4
    expected = 1.0 - math.exp(-3.0 * h * math.tan(theta))
    assert abs(expected - 0.8749) < 1e-4
    assert abs(reward[0].item() - expected) < 1e-5, (reward[0].item(), expected)
    assert reward[1].item() < 1e-5, reward[1].item()


if __name__ == "__main__":
    test_matches_original()
    test_level_drone_over_centre()
    test_level_drone_far_to_the_side()
    test_tilted_drone()
    print("PASS")
