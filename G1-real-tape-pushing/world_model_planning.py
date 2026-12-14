"""World Model Planning for a registered set of G1 tape-pushing skills."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np

from g1_io import Detection, Frame, State
from sonic import Reference


@dataclass(frozen=True)
class Observation:
    frame: Frame
    state: State
    target: Detection


@dataclass(frozen=True)
class Transition:
    """A measured pair around one acknowledged skill, for local model fitting."""
    before: Observation
    skill: str
    reference: Reference
    after: Observation


class Predictor(Protocol):
    def __call__(self, *, observation: Observation, candidates: dict[str, Reference],
                 hz: int) -> dict[str, tuple[float, float]]:
        """Predict the final tape centre in tabletop metres for each candidate."""
        ...


def load_world_model(checkpoint: str | Path, adapter: str) -> Predictor:
    """Load a trusted local factory once, before entering the control loop."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    module, _, name = adapter.partition(':')
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split('.')):
        raise ValueError('Expected a module:factory adapter')
    predict = getattr(import_module(module), name)(path)
    if not callable(predict):
        raise TypeError('The adapter factory must return a predictor')
    return predict


def select_skill(predict: Predictor, observation: Observation,
                 candidates: dict[str, Reference], *, hz: int) -> str:
    """Prefer the greatest predicted clearance from the square boundary."""
    if not candidates:
        raise ValueError('At least one candidate is required')
    # The model sees copies. Only the controller's validated packets can be sent.
    result = predict(observation=deepcopy(observation), candidates=deepcopy(candidates), hz=hz)
    if not isinstance(result, dict) or (result and result.keys() != candidates.keys()):
        raise ValueError('Return one centre per candidate or an empty dictionary')
    if not result:
        return next(iter(candidates))
    goal = np.asarray(observation.target.goal_xy, dtype=float)
    distances = {}
    for name in candidates:
        xy = np.asarray(result[name])
        if xy.shape != (2,) or xy.dtype.kind not in 'iuf' or not np.isfinite(xy).all():
            raise ValueError('Expected two finite coordinates per candidate')
        with np.errstate(over='raise', invalid='raise'):
            distances[name] = float(np.max(np.abs(xy - goal)))
    # Maximizing half_width - radius - distance preserves skill order on ties.
    return min(distances, key=distances.get)
