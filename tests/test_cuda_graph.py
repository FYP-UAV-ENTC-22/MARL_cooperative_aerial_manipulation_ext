"""CapturedStep (common/cuda_graph.py) against plain eager execution, on the real flight-stack models. Needs CUDA.

    python tests/test_cuda_graph.py        (any Python with torch, e.g. Isaac Sim's)

Two identical copies of the flight stack, RAPTOR and the motor models are stepped side by side, one eagerly and one
through a CUDA graph, with new setpoints between steps and half the environments reset halfway. With the noise
levels at zero both copies are deterministic, so every output must match exactly. The package itself cannot be
imported without Isaac Sim, so the sub-packages are loaded under a stub parent, as in test_flight_stack.py.
"""

from __future__ import annotations

import sys
import torch
import types
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[1] / "exts/MARL_mav_carry_ext/MARL_mav_carry_ext"
_stub = types.ModuleType("MARL_mav_carry_ext")
_stub.__path__ = [str(_root)]
sys.modules.setdefault("MARL_mav_carry_ext", _stub)
# controllers/__init__ imports the geometric controller, which needs Isaac Lab; raptor.py and motor_model.py do not
_controllers = types.ModuleType("MARL_mav_carry_ext.controllers")
_controllers.__path__ = [str(_root / "controllers")]
sys.modules.setdefault("MARL_mav_carry_ext.controllers", _controllers)

from MARL_mav_carry_ext.common import CapturedStep  # noqa: E402
from MARL_mav_carry_ext.vehicle import FlightStack, FlightStackCfg  # noqa: E402

DT = 1.0 / 400.0
N, D = 256, 3
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA device")


def _quiet_cfg() -> FlightStackCfg:
    """The stack with every noise level at zero: delays stay random per episode, samples are deterministic."""
    cfg = FlightStackCfg()
    for c in (cfg.estimator.imu, cfg.estimator.gnss):
        for name in vars(c):
            if "_std" in name:
                value = getattr(c, name)
                setattr(c, name, (0.0, 0.0) if isinstance(value, tuple) else 0.0)
    cfg.estimator.yaw_bias_std = 0.0
    cfg.dds.state_jitter_s = 0.0
    cfg.wifi.jitter_s, cfg.wifi.late_probability = 0.0, 0.0
    for name in ("pos_noise_std_xy", "pos_noise_std_z", "tilt_noise_std", "yaw_noise_std"):
        setattr(cfg.payload, name, (0.0, 0.0))
    cfg.payload.pos_bias_std_xy = cfg.payload.pos_bias_std_z = cfg.payload.yaw_bias_std = 0.0
    return cfg


class _Truth:
    """The true state the env would read from the simulator, kept in fixed tensors and written in place."""

    def __init__(self, dev):
        self.pos = torch.zeros(N, D, 3, device=dev)
        self.rot = torch.eye(3, device=dev).repeat(N, D, 1, 1)
        self.vel = torch.zeros(N, D, 3, device=dev)
        self.ang_vel = torch.zeros(N, D, 3, device=dev)
        self.payload_pos = torch.zeros(N, 3, device=dev)
        self.payload_rot = torch.eye(3, device=dev).repeat(N, 1, 1)
        self.omega = torch.full((N, D, 4), 1200.0, device=dev)
        self.esc_out = torch.zeros(N, D, 4, device=dev)

    def set(self, t: float) -> None:
        """Every drone on a circle of 1 m at 1 rad/s, rolling with it; the payload 3 m below the centre."""
        phase = torch.arange(D, device=self.pos.device) * 2.1 + t
        self.pos[..., 0], self.pos[..., 1], self.pos[..., 2] = torch.cos(phase), torch.sin(phase), 3.5
        self.vel[..., 0], self.vel[..., 1] = -torch.sin(phase), torch.cos(phase)
        c, s = torch.cos(0.1 * phase), torch.sin(0.1 * phase)
        self.rot[..., 1, 1], self.rot[..., 1, 2], self.rot[..., 2, 1], self.rot[..., 2, 2] = c, -s, s, c
        self.ang_vel[..., 0] = 0.1
        self.payload_pos[:, 2] = 0.5 + 0.1 * t
        self.omega[...] = 1200.0 + 100.0 * torch.sin(phase).unsqueeze(-1)


def _make_stack(dev) -> FlightStack:
    stack = FlightStack(_quiet_cfg(), N, D, DT, dev)
    truth = _Truth(dev)
    truth.set(0.0)
    torch.manual_seed(0)
    stack.reset(
        torch.arange(N, device=dev),
        truth.pos,
        truth.rot,
        truth.vel,
        truth.ang_vel,
        truth.payload_pos,
        truth.payload_rot,
        truth.omega,
    )
    return stack, truth


@needs_cuda
def test_flight_stack_graph_matches_eager():
    dev = "cuda"
    eager, eager_truth = _make_stack(dev)
    graphed, graphed_truth = _make_stack(dev)

    def step(stack, truth):
        stack.step(truth.pos, truth.rot, truth.vel, truth.ang_vel, truth.payload_pos, truth.payload_rot)
        truth.esc_out.copy_(stack.esc(truth.omega))

    captured = CapturedStep(
        lambda: step(graphed, graphed_truth),
        objects=[graphed],
        attributes=[
            (graphed_truth, ["pos", "rot", "vel", "ang_vel", "payload_pos", "payload_rot", "omega", "esc_out"])
        ],
    )
    half = torch.arange(0, N, 2, device=dev)
    for k in range(1, 301):
        t = k * DT
        for stack, truth in ((eager, eager_truth), (graphed, graphed_truth)):
            truth.set(t)
            # a new setpoint replaces stack.commanded outside the graph, as the env does at 50 Hz
            stack.command(
                torch.full((N, D, 3), t, device=dev),
                torch.zeros(N, D, 3, device=dev),
                torch.full((N, D), 0.1 * t, device=dev),
            )
        if k == 150:
            for stack, truth in ((eager, eager_truth), (graphed, graphed_truth)):
                torch.manual_seed(1)
                stack.reset(
                    half,
                    truth.pos,
                    truth.rot,
                    truth.vel,
                    truth.ang_vel,
                    truth.payload_pos,
                    truth.payload_rot,
                    truth.omega,
                )
        step(eager, eager_truth)
        captured()

    torch.cuda.synchronize()
    pairs = [
        *zip(eager.raptor_inputs(), graphed.raptor_inputs()),
        *zip(eager.policy_drone_state(), graphed.policy_drone_state()),
        *zip(eager.policy_payload_pose(), graphed.policy_payload_pose()),
        (eager_truth.esc_out, graphed_truth.esc_out),
    ]
    worst = max((a - b).abs().max().item() for a, b in pairs)
    assert captured.graph is not None and len(captured.tracked) > 20
    assert worst == 0.0, f"graph and eager differ by up to {worst}"
    print(f"flight stack: {len(captured.tracked)} state tensors kept in place, 300 steps, max |eager - graph| = 0")


@needs_cuda
def test_raptor_and_motors_graph_match_eager():
    from MARL_mav_carry_ext.controllers.motor_model import RotorMotor
    from MARL_mav_carry_ext.controllers.raptor import RaptorController

    dev = "cuda"
    models = []
    for _ in range(2):
        raptor = RaptorController(N, D, dev)
        raptor.reset_px4()
        tau = torch.full((N, 1), 0.02, device=dev)
        motors = [RotorMotor(N, torch.full((N, 4), 1200.0, device=dev)) for _ in range(D)]
        for m in motors:
            m.tau_up = m.tau_down = tau
        io = types.SimpleNamespace(obs=torch.zeros(N, D, 18, device=dev), thrust=torch.zeros(N, D, 4, device=dev))
        models.append((raptor, motors, io, tau))

    def step(raptor, motors, io):
        action = raptor.step_px4(io.obs, 4)
        omega = 150.0 + 1000.0 * (action + 1.0) * 0.5
        for i, m in enumerate(motors):
            io.thrust[:, i] = m.get_motor_thrusts_moments(omega[:, i], DT)[0]

    raptor_g, motors_g, io_g, tau_g = models[1]
    step(raptor_g, motors_g, io_g)  # first call eager: RAPTOR creates its PX4 executor state on first use
    step(models[0][0], models[0][1], models[0][2])
    captured = CapturedStep(
        lambda: step(raptor_g, motors_g, io_g), objects=[raptor_g, *motors_g], attributes=[(io_g, ["obs", "thrust"])]
    )
    gen = torch.Generator(device=dev).manual_seed(3)
    for k in range(200):
        obs = 0.3 * torch.randn(N, D, 18, device=dev, generator=gen)
        for raptor, motors, io, tau in models:
            io.obs.copy_(obs)
            if k == 100:
                raptor.reset_px4(torch.arange(0, N, 3, device=dev))
                for m in motors:
                    m.reset(torch.arange(0, N, 3, device=dev))
                tau[::2] = 0.035
        step(*models[0][:3])
        captured()
    torch.cuda.synchronize()
    worst = max(
        (models[0][2].thrust - io_g.thrust).abs().max().item(),
        (models[0][0].hidden_state - raptor_g.hidden_state).abs().max().item(),
    )
    assert worst == 0.0, f"graph and eager differ by up to {worst}"
    print("RAPTOR + motors: 200 steps with resets and new motor lags, max |eager - graph| = 0")


@needs_cuda
def test_refuses_python_counters():
    class Counter:
        def __init__(self):
            self.count = 0
            self.x = torch.zeros(4, device="cuda")

        def step(self):
            self.count += 1
            self.x += 1.0

    c = Counter()
    with pytest.raises(RuntimeError, match="Counter.count"):
        CapturedStep(c.step, objects=[c])()
    print("python counter: refused")


if __name__ == "__main__":
    test_flight_stack_graph_matches_eager()
    test_raptor_and_motors_graph_match_eager()
    test_refuses_python_counters()
