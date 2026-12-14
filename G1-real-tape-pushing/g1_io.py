"""Camera frames and named joint feedback for the Unitree G1."""
from dataclasses import dataclass

import numpy as np


def paired(parts):
    return tuple(f'{side}_{part}_joint' for side in ('left', 'right') for part in parts)


ARM14 = paired(('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
BODY29 = (paired(('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'))
          + ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint') + ARM14)


def named(values, names, expected):
    """Validate the entire source schema before reordering the final axis."""
    names = tuple(names)
    a = np.asarray(values, dtype=np.float64)
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError('Duplicate, missing or unknown G1 joints')
    if a.ndim not in (1, 2) or a.shape[-1] != len(expected) or not np.isfinite(a).all():
        raise ValueError('Expected finite joint values matching the declared names')
    return a[..., [names.index(n) for n in expected]]


@dataclass(frozen=True)
class State:
    time_ns: int
    q: np.ndarray
    dq: np.ndarray
    root_wxyz: np.ndarray

    @classmethod
    def from_named(cls, time_ns, names, q, dq, root_wxyz):
        """Measured telemetry from the deployment, with a declared source order."""
        names = tuple(names)
        q, dq = named(q, names, BODY29), named(dq, names, BODY29)
        root = np.asarray(root_wxyz, dtype=float)
        if (q.ndim != 1 or dq.ndim != 1 or root.shape != (4,)
                or not np.isclose(np.linalg.norm(root), 1, atol=1e-4)):
            raise ValueError('Expected one state and a unit root quaternion')
        return cls(time_ns, q, dq, root.copy())


@dataclass(frozen=True)
class Frame:
    time_ns: int
    rgb: np.ndarray
    calibration_id: str
    depth_m: np.ndarray | None = None


@dataclass(frozen=True)
class Detection:
    # Positions in the same calibrated tabletop coordinate system, in metres.
    tape_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    radius: float
    half_width: float
    confidence: float
    hand_clear: bool
