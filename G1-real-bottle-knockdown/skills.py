"""Cartesian sweep targets used in the G1 demo. IK and timing belong to the application."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bottle_task import Candidate, Lock


@dataclass(frozen=True)
class Sweep:
    """Contact-point targets in metres, ordered from lift through follow-through."""

    name: str
    arm: str
    lift: np.ndarray
    approach: np.ndarray
    align: np.ndarray
    sweep: np.ndarray  # five xyz points
    palm_offset_m: float = 0.065  # along the local palm x axis, with the demo hand posture


def sweeps(target: Lock, base_y_m: float):
    """Yield the two skills in their recorded order, relative to the standing midline."""
    if not np.isfinite(base_y_m):
        raise ValueError("Invalid standing midline")
    x, y, z = target.center
    left = y > base_y_m
    arm, sign = ("left", 1.0) if left else ("right", -1.0)
    outside_y = y + sign * 0.14
    lift_y = sign * max(0.32, abs(outside_y) + 0.035)
    for name, fraction in (("sweep_side", 0.075), ("sweep_high", 0.22)):
        # Use only the visible span, even when the cap is above the frame.
        height = z + fraction * target.height
        align = np.array([x - 0.012, outside_y, height])
        path = np.array(
            [
                [x - 0.012, y + sign * offset, height]
                for offset in (0.088, 0.04, 0.0, -0.047, -0.095)
            ]
        )
        yield Sweep(
            name,
            arm,
            np.array([0.18, lift_y, min(height + 0.02, 1.16)]),
            align + [0.0, 0.0, 0.04],
            align,
            path,
        )


def plan_sweeps(
    target: Lock,
    base_y_m: float,
    compile_sweep: Callable[[Sweep], Candidate | None],
    *,
    alternatives=False,
) -> dict[str, Candidate]:
    """The local compiler returns a validated candidate or None for an infeasible path."""
    options = {}
    for sweep in sweeps(target, base_y_m):
        candidate = compile_sweep(sweep)
        if candidate is None:
            continue
        if (candidate.skill, candidate.arm) != (sweep.name, sweep.arm):
            raise ValueError("The compiled skill or arm differs from the requested sweep")
        options[sweep.name] = candidate
        if not alternatives:
            break
    return options
