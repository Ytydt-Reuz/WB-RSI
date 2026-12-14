"""SONIC joint-stream v1 adapter. No sockets, DDS writers or implicit motor control."""
from dataclasses import dataclass
import json

import numpy as np

from g1_io import BODY29, named

HZ = 50
# Map the sensor interface's BODY29 order to SONIC's IsaacLab order.
SONIC29 = tuple(BODY29[i] for i in (
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23,
    5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28))
HEADER_BYTES = 1280


@dataclass(frozen=True)
class Reference:
    names: tuple[str, ...]
    joint_pos: np.ndarray   # N x 29, first sample one tick after the current state
    joint_vel: np.ndarray   # N x 29, same order, rad/s
    body_quat: np.ndarray   # N x 4, root wxyz in the deployment heading frame


def _packet(q, dq, root, index):
    # One pose per message. Match gear_sonic's pack_pose_message(version=1).
    fields, payload = [], []
    for name, value, dtype in [('joint_pos', q, '<f8'), ('joint_vel', dq, '<f8'),
                               ('body_quat', root, '<f8'), ('frame_index', index, '<i8')]:
        a = np.asarray([value], dtype=dtype)
        fields.append(dict(name=name, dtype='i64' if dtype == '<i8' else 'f64', shape=list(a.shape)))
        payload.append(a.tobytes())
    header = json.dumps(dict(v=1, endian='le', count=1, fields=fields),
                        separators=(',', ':')).encode()
    if len(header) > HEADER_BYTES:
        raise ValueError('SONIC header too large')
    return b'pose' + header.ljust(HEADER_BYTES, b'\0') + b''.join(payload)


def pose_packets(ref, state, limits, first_index):
    """Validate the entire reference before producing any SONIC stream messages."""
    q = named(ref.joint_pos, ref.names, BODY29)
    dq = named(ref.joint_vel, ref.names, BODY29)
    root = np.asarray(ref.body_quat, dtype=float)
    n = len(q)
    if (q.shape != (n, 29) or dq.shape != q.shape or not 0 < n <= HZ*limits.max_duration_s
            or root.shape != (n, 4) or not np.allclose(np.linalg.norm(root, axis=1), 1, atol=1e-4)
            or type(first_index) is not int or not 0 <= first_index <= 2**63-n):
        raise ValueError('Invalid SONIC reference, frame index or block duration')
    points = np.vstack([state.q, q])
    if np.any(points < limits.lower) or np.any(points > limits.upper):
        raise ValueError('Joint position outside site limits')
    if (np.any(np.abs(dq) > limits.speed)
            or np.any(np.abs(np.diff(points, axis=0))*HZ > limits.speed)):
        raise ValueError('Joint speed outside site limits')
    rotations = np.vstack([state.root_wxyz, root])
    rotations = rotations / np.linalg.norm(rotations, axis=1, keepdims=True)
    dots = np.sum(rotations[:-1]*rotations[1:], axis=1)
    if not np.all(2*HZ*np.arccos(np.clip(abs(dots), 0, 1)) <= limits.root_speed):
        raise ValueError('Root angular speed outside site limits')
    q = named(q, BODY29, SONIC29)
    dq = named(dq, BODY29, SONIC29)
    return tuple(_packet(q[i], dq[i], root[i], first_index+i) for i in range(n))
