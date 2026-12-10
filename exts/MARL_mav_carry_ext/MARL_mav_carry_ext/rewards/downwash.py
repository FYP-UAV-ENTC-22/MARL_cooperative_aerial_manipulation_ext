"""Downwash reward: keep each drone's rotor wash off the payload.

A drone blows air down its thrust line, its body z-axis. Follow that line to where it crosses the payload's plane
(through the payload centre, normal to the payload's body z-axis) and measure how far from the centre it lands.
The drone whose wash lands closest sets the reward:

    reward = 1 - exp(-scaling_factor * min over drones of that distance)

0 when some drone blows straight at the payload centre, approaching 1 as every drone's wash misses it.
Rotations are body-to-world matrices, so a body's z-axis in the world frame is column 2.
"""

from __future__ import annotations

import torch


def downwash_reward(payload_position: torch.Tensor, payload_rotation: torch.Tensor, drone_positions: torch.Tensor,
                    drone_rotations: torch.Tensor, scaling_factor: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
    """(num_envs,) in [0, 1].

    payload_position (num_envs, 3), payload_rotation (num_envs, 3, 3), drone_positions (num_envs, num_drones, 3),
    drone_rotations (num_envs, num_drones, 3, 3). `eps` is added to the cosine between a thrust line and the plane
    normal so a line parallel to the plane gives a far-away crossing rather than a division by zero.
    """
    normal = payload_rotation[..., :, 2].unsqueeze(1)  # (num_envs, 1, 3)
    thrust_axis = drone_rotations[..., :, 2]  # (num_envs, num_drones, 3)
    # How far along each thrust line the plane is, then where the line crosses it.
    t = (normal * (payload_position.unsqueeze(1) - drone_positions)).sum(-1, keepdim=True) / (
        (normal * thrust_axis).sum(-1, keepdim=True) + eps
    )
    crossing = drone_positions + t * thrust_axis
    distance = torch.norm(crossing - payload_position.unsqueeze(1), dim=-1)  # (num_envs, num_drones)
    return 1.0 - torch.exp(-scaling_factor * distance.min(dim=-1).values)
