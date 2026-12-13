"""Checks of the unequal-drone draws (vehicle/drone_variation.py) without Isaac Sim: python tests/test_drone_variation.py"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

_root = Path(__file__).resolve().parents[1] / "exts/MARL_mav_carry_ext/MARL_mav_carry_ext"
_stub = types.ModuleType("MARL_mav_carry_ext")
_stub.__path__ = [str(_root)]
sys.modules.setdefault("MARL_mav_carry_ext", _stub)

from MARL_mav_carry_ext.vehicle import DroneVariationCfg, draw_teams  # noqa: E402

T2W = 3.127


def test_draws_stay_in_range():
    torch.manual_seed(0)
    cfg = DroneVariationCfg()
    teams = draw_teams(cfg, 4096, 3, T2W, "cpu")
    v = teams.varied
    assert abs(v.float().mean().item() - (1.0 - cfg.unchanged_share)) < 0.03
    for x in (teams.mass, teams.thrust, teams.inertia):
        assert (x[~v] == 1.0).all()
    eps = 1e-4
    for name, x, (low, high) in (
        ("mass", teams.mass, cfg.mass),
        ("thrust-to-weight", teams.thrust / teams.mass * T2W, cfg.thrust_to_weight),
        ("agility", teams.thrust / teams.inertia, cfg.agility),
    ):
        x = x[v]
        assert x.min() >= low - eps and x.max() <= high + eps, name
        assert x.min() < low * 1.05 and x.max() > high * 0.95, name
    # the drones of a team differ
    assert (teams.mass[v].std(dim=1) > 0).all()
    print("drone variation draws: ok")


if __name__ == "__main__":
    test_draws_stay_in_range()
