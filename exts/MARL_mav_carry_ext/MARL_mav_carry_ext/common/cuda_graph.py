"""Run a stateful step of plain PyTorch code as one CUDA graph.

The models stepped once per physics step (flight stack, RAPTOR, motors) launch hundreds of small kernels on
tensors of a few thousand elements, so their cost is launch overhead, not arithmetic: about 16 ms per policy step
whether there are 2048 envs or 4096. A CUDA graph launches all of them at once.

A graph replays the kernels it recorded on the memory it recorded them with. The models keep their state as
tensor attributes and often *replace* one (``self.x = torch.where(...)``) instead of writing into it; a graph
would keep reading the old tensor. ``CapturedStep`` makes that safe without changing the models:

* it records every tensor attribute of the objects it is given (recursively through this package's objects), and
  at the end of the captured step copies each replaced attribute back into the tensor it had, so the graph always
  reads and writes the same memory;
* before each replay it does the same for attributes replaced *outside* the graph (a reset, a new setpoint);
* it refuses to capture if a Python number on those objects changes from one step to the next (a counter kept as
  an ``int`` would be frozen into the graph), naming the attribute.

The step must not synchronize with the CPU (``.item()``, ``if tensor.any()``) and must take its inputs from the
recorded attributes, not from arguments.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Iterable

_PACKAGE = __name__.split(".")[0]


def _is_state_object(value) -> bool:
    return type(value).__module__.startswith(_PACKAGE) and hasattr(value, "__dict__")


def _children(value) -> list:
    """The objects of this package held by an attribute: the value itself, or the items of a list, tuple or dict."""
    if isinstance(value, dict):
        value = list(value.values())
    items = value if isinstance(value, (list, tuple)) else [value]
    return [item for item in items if _is_state_object(item)]


class CapturedStep:
    """``step()`` run as one CUDA graph, with the state of ``objects`` and ``attributes`` kept in place.

    Args:
        step: the function to capture; it takes no arguments.
        objects: objects whose tensor attributes are the step's state, searched recursively through attributes,
            lists, tuples and dicts holding objects of this package (``torch.nn.Module`` parameters, buffers and
            submodules are left alone: they do not change).
        attributes: ``(owner, names)`` pairs for state on objects that are not searched, such as the environment.
        warmup: eager calls before capture, on a side stream, as CUDA graphs require.

    The first call warms up and captures; the state the warm-up steps produced is then put back, so every call,
    the first included, advances the state by exactly one step.
    """

    def __init__(
        self,
        step: Callable[[], None],
        objects: Iterable = (),
        attributes: Iterable[tuple[object, Iterable[str]]] = (),
        warmup: int = 3,
    ):
        self.step = step
        self.objects = list(objects)
        self.attributes = [(owner, list(names)) for owner, names in attributes]
        self.warmup = warmup
        self.graph: torch.cuda.CUDAGraph | None = None
        self.tracked: list[tuple[object, str, torch.Tensor]] = []

    def __call__(self) -> None:
        if self.graph is None:
            self._capture()
        self._restore_bindings()
        self.graph.replay()

    # --------------------------------------------------------------------------------------------------- state
    def _walk(self) -> tuple[list[tuple[object, str, torch.Tensor]], list[tuple[object, str, object]]]:
        tensors, scalars, seen = [], [], set()

        def visit(obj) -> None:
            if id(obj) in seen:
                return
            seen.add(id(obj))
            module = isinstance(obj, torch.nn.Module)
            for name, value in vars(obj).items():
                if torch.is_tensor(value):
                    if not isinstance(value, torch.nn.Parameter):
                        tensors.append((obj, name, value))
                elif isinstance(value, (bool, int, float)):
                    scalars.append((obj, name, value))
                elif not module:  # a module's parameters, buffers and submodules do not change
                    for item in _children(value):
                        visit(item)

        for obj in self.objects:
            visit(obj)
        for owner, names in self.attributes:
            for name in names:
                value = getattr(owner, name, None)
                if torch.is_tensor(value):
                    tensors.append((owner, name, value))
        return tensors, scalars

    def _restore_bindings(self) -> None:
        """Copy every replaced attribute back into its recorded tensor and point the attribute at it again.

        Sources that are themselves recorded tensors are cloned first, so a swap (``self.d2 = self.d1``) copies
        the old value, not one overwritten earlier in the same pass.
        """
        recorded = {id(t) for _, _, t in self.tracked}
        moves = []
        for owner, name, static in self.tracked:
            current = getattr(owner, name)
            if current is not static:
                moves.append((owner, name, static, current.clone() if id(current) in recorded else current))
        for owner, name, static, source in moves:
            static.copy_(source)
            setattr(owner, name, static)

    # ------------------------------------------------------------------------------------------------- capture
    def _capture(self) -> None:
        self.tracked, scalars = self._walk()
        snapshot = [t.clone() for _, _, t in self.tracked]

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(self.warmup):
                self.step()
                self._restore_bindings()
        torch.cuda.current_stream().wait_stream(side)

        changed = [f"{type(o).__name__}.{n}: {v} -> {getattr(o, n)}" for o, n, v in scalars if getattr(o, n) != v]
        if changed:
            self._put_back(snapshot)
            raise RuntimeError("Cannot capture: Python numbers change from step to step: " + "; ".join(changed))

        graph = torch.cuda.CUDAGraph()
        # thread_local: Isaac Sim's own threads keep using CUDA while this thread captures
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            self.step()
            self._restore_bindings()
        self._put_back(snapshot)
        self.graph = graph

    def _put_back(self, snapshot: list[torch.Tensor]) -> None:
        """Undo the warm-up steps (capture itself runs nothing)."""
        for (owner, name, static), saved in zip(self.tracked, snapshot):
            static.copy_(saved)
            setattr(owner, name, static)
