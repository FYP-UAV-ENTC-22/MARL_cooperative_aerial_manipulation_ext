"""Teams of unequal drones: how much each simulated drone differs from the asset's.

Nothing here is told to either controller. RAPTOR identifies the drone it flies from how it responds; the policy has
to learn not to rely on anything that depends on the drone, such as how far it tilts under a given cable pull.

The default ranges stay inside what RAPTOR was trained on (arXiv 2509.11481, "Sampling Quadrotors": thrust-to-weight
1.5 to 5, torque-to-inertia 40 to 1200) and what it flew alone without shaking in the 11 Dec 2026 tests: past about
60 ms of motor lag RAPTOR itself shakes, with no policy on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..common import draw_uniform


@dataclass
class DroneVariationCfg:
    # drone mass over the asset's, log-uniform: an S500 (1.5 kg) becomes 0.6 to 3 kg
    mass: tuple[float, float] = (0.4, 2.0)
    # full thrust over weight, without the payload's share (S500: 3.1)
    thrust_to_weight: tuple[float, float] = (1.8, 5.0)
    # torque over inertia, relative to the asset's. An S500 is at about 890, so 1.35 is RAPTOR's 1200.
    agility: tuple[float, float] = (0.35, 1.35)
    # motor lag of each drone, drawn every episode
    motor_lag_s: tuple[float, float] = (0.0, 0.06)
    # share of environments that keep three of the asset's drones, with the task's own motor lag
    unchanged_share: float = 0.25


@dataclass
class DroneTeams:
    """Ratios to the asset's drone, (num_envs, num_drones), and which environments were changed at all (num_envs,)."""

    mass: torch.Tensor
    thrust: torch.Tensor
    inertia: torch.Tensor
    varied: torch.Tensor


def draw_teams(cfg: DroneVariationCfg, num_envs: int, num_drones: int, asset_thrust_to_weight: float,
               device) -> DroneTeams:
    """One team per environment, for the whole run: PhysX takes new masses from the CPU, too slow for every reset."""
    shape = (num_envs, num_drones)
    mass = torch.exp(draw_uniform((math.log(cfg.mass[0]), math.log(cfg.mass[1])), shape, device))
    thrust = mass * draw_uniform(cfg.thrust_to_weight, shape, device) / asset_thrust_to_weight
    inertia = thrust / draw_uniform(cfg.agility, shape, device)
    varied = torch.rand(num_envs, device=device) >= cfg.unchanged_share
    one = torch.ones(shape, device=device)
    keep = varied.unsqueeze(-1)
    return DroneTeams(*(torch.where(keep, x, one) for x in (mass, thrust, inertia)), varied)
