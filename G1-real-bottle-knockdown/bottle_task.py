"""One elevated-bottle attempt. Ports own sensing, planning and execution."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class Measurement:
    frame: int
    time_s: float
    center: np.ndarray  # midpoint of the observed body, metres, fixed support frame
    base_z: float
    height: float  # visible span when top_clipped, never an inferred full height
    bbox: tuple
    score: float
    top_clipped: bool = False


@dataclass(frozen=True)
class Lock:
    observations: tuple[Measurement, ...]

    @property
    def top_clipped(self):
        return any(m.top_clipped for m in self.observations)

    @property
    def center(self):
        return np.median([m.center for m in self.observations], axis=0)

    @property
    def height(self):
        return float(np.median([m.height for m in self.observations]))

    @property
    def base_z(self):
        return float(np.median([m.base_z for m in self.observations]))


MAX_SPREAD_M = 0.018
CONTROL_HZ = 50


def lock_three(samples):
    """Lock the visible bottle body in a single, fixed task frame."""
    if len(samples) != 3:
        return None
    xyz = np.asarray([s.center for s in samples])
    times = np.asarray([s.time_s for s in samples])
    if (
        xyz.shape != (3, 3)
        or not np.isfinite(xyz).all()
        or not np.isfinite(times).all()
        or not np.all(np.diff(times) > 0)
        or any(b.frame <= a.frame for a, b in zip(samples, samples[1:]))
        or np.linalg.norm(np.ptp(xyz, axis=0)) > MAX_SPREAD_M
    ):
        return None
    return Lock(tuple(samples))


def recheck(before: Lock, current: Lock | None) -> str | None:
    """A new three-frame window must confirm the position used for planning."""
    if current is None:
        return "recheck_missing"
    first, last = current.observations[0], before.observations[-1]
    if first.time_s <= last.time_s or first.frame <= last.frame:
        return "reused_measurements"
    if np.linalg.norm(before.center - current.center) > MAX_SPREAD_M:
        return "changed_target"
    return None


@dataclass(frozen=True)
class Candidate:
    skill: str
    arm: str
    names: tuple[str, ...]
    references: tuple[np.ndarray, ...]  # each Nx32, body29 + heading-relative rotvec

    def __post_init__(self):
        if not self.skill or self.arm not in ("left", "right"):
            raise ValueError("A candidate needs a skill and a G1 arm")
        if len(self.names) != 32 or len(set(self.names)) != 32 or not self.references:
            raise ValueError("Expected 32 distinct fields and at least one block")
        for block in self.references:
            if (
                block.ndim != 2
                or block.shape[1] != 32
                or len(block) == 0
                or block.dtype.kind not in "iuf"
                or not np.isfinite(block).all()
            ):
                raise ValueError("Each reference block must be a finite N x 32 array")


class WorldModel(Protocol):
    def __call__(
        self, *, observation: Lock, candidates: dict[str, Candidate], hz: int
    ) -> dict[str, float]:
        """Higher is better. Empty means no supported ranking."""
        ...


class Deployment(Protocol):
    def begin(self):
        ...

    def look(self, view: str):
        ...

    def locate(self) -> Lock | None:
        ...

    def plan(self, observation: Lock) -> dict[str, Candidate]:
        ...

    def execute(self, candidate: Candidate, lock: Lock):
        ...

    def verify(self, before: Lock) -> str:
        ...

    def return_to_stand(self):
        ...

    def hold(self):
        ...


def choose(candidates, observation, model):
    if not candidates:
        raise ValueError("No feasible sweep")
    if any(name != candidate.skill for name, candidate in candidates.items()):
        raise ValueError("Each candidate must be keyed by its skill name")
    if model is not None and len(candidates) > 1:
        scores = model(
            observation=deepcopy(observation), candidates=deepcopy(candidates), hz=CONTROL_HZ
        )
        if not isinstance(scores, dict):
            raise ValueError("Expected a score mapping")
        if scores:
            if scores.keys() != candidates.keys() or not all(
                isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(float(v))
                for v in scores.values()
            ):
                raise ValueError("Expected one finite score per candidate")
            return max(candidates, key=lambda name: float(scores[name])), "world_model"
        return next(iter(candidates)), "unsupported_prediction"
    return next(iter(candidates)), "frozen_order" if model is None else "single_feasible"


def console(event, **details):
    print(event, details)


def run_task(
    site: Deployment,
    *,
    enable_motion=False,
    world_model: WorldModel | None = None,
    observe: Callable[[str | None], str | None] | None = None,
    log: Callable = console,
):
    """An optional observer moves to a view and returns its replayable name.

    The observer receives the previous failure (None on entry). Returning None
    ends the search. Only fresh local measurements can authorize a sweep.
    """
    if enable_motion is not True:
        raise PermissionError("Explicit execution required")
    try:
        site.begin()
        reason = None
        fixed_views = iter(("look_up", "second_view"))
        while True:
            if observe is None:
                viewpoint = next(fixed_views, None)
                if viewpoint is not None:
                    site.look(viewpoint)
            else:
                viewpoint = observe(reason)
            if viewpoint is None:
                break
            before = site.locate()
            if before is None:
                reason = "no_lock"
                log("no_lock", view=viewpoint)
                continue
            options = site.plan(before)
            if not options:
                reason = "no_feasible_plan"
                log("no_feasible_plan", view=viewpoint)
                continue
            selected, origin = choose(options, before, world_model)
            action = options[selected]
            log("selection", view=viewpoint, skill=action.skill, arm=action.arm, origin=origin)
            # Planning can take arbitrarily long. Measure again at the held view.
            current = site.locate()
            reason = recheck(before, current)
            if reason is not None:
                log(reason, view=viewpoint)
                continue
            site.execute(action, current)
            site.look(viewpoint)
            result = site.verify(current)
            site.return_to_stand()
            return dict(
                outcome=result,
                executed=True,
                view=viewpoint,
                skill=action.skill,
                arm=action.arm,
                selection=origin,
            )
        site.return_to_stand()
        return dict(outcome="no_lock_or_plan", executed=False, reason=reason or "no_usable_view")
    except BaseException:
        site.hold()
        raise
