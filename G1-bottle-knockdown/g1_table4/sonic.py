"""Frozen SONIC joint29 inference, ported from pinned HumanoidArena NumPy code.

Every joint vector is in JOINT_NAMES (SONIC IsaacLab) order. The root reference
quaternion and measured root quaternion must use the same world frame; no
implicit heading realignment is applied. This module does not step simulation,
clip policy actions, supply fallback poses, or claim successful robot control.

Source: HumanoidArena 68479287a784a69be9ce6ad739311d2f11f75ef9,
action_provider_sonic.py lines 706--887, 2620--2657, 3225--3282, 4932--5228.
The pinned Arena PD gains include its published ankle/shoulder/elbow changes;
they are not presented as the unmodified GR00T C++ gains.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


JOINT_NAMES = (
    'left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint',
    'left_hip_roll_joint', 'right_hip_roll_joint', 'waist_roll_joint',
    'left_hip_yaw_joint', 'right_hip_yaw_joint', 'waist_pitch_joint',
    'left_knee_joint', 'right_knee_joint', 'left_shoulder_pitch_joint',
    'right_shoulder_pitch_joint', 'left_ankle_pitch_joint',
    'right_ankle_pitch_joint', 'left_shoulder_roll_joint',
    'right_shoulder_roll_joint', 'left_ankle_roll_joint',
    'right_ankle_roll_joint', 'left_shoulder_yaw_joint',
    'right_shoulder_yaw_joint', 'left_elbow_joint', 'right_elbow_joint',
    'left_wrist_roll_joint', 'right_wrist_roll_joint',
    'left_wrist_pitch_joint', 'right_wrist_pitch_joint',
    'left_wrist_yaw_joint', 'right_wrist_yaw_joint',
)
DEFAULT_Q = np.array([
    -.312, -.312, 0., 0., 0., 0., 0., 0., 0., .669, .669, .2, .2,
    -.363, -.363, .2, -.2, 0., 0., 0., 0., .6, .6, 0., 0., 0., 0., 0., 0.,
], np.float32)
ACTION_SCALE = np.array([
    .3506614566, .3506614566, .5475464463, .3506614566, .3506614566,
    .4385773242, .5475464463, .5475464463, .4385773242, .3506614566,
    .3506614566, .4385773242, .4385773242, .4385773242, .4385773242,
    .4385773242, .4385773242, .4385773242, .4385773242, .4385773242,
    .4385773242, .4385773242, .4385773242, .4385773242, .4385773242,
    .0745008737, .0745008737, .0745008737, .0745008737,
], np.float32)
KP = np.array([
    99.02755, 99.02755, 40.168964, 99.02755, 99.02755, 28.445627,
    40.168964, 40.168964, 28.445627, 99.02755, 99.02755, 14.222814,
    14.222814, 48.445627, 48.445627, 34.222814, 34.222814, 28.445627,
    28.445627, 24.222814, 24.222814, 19.222814, 19.222814, 14.222814,
    14.222814, 16.77876, 16.77876, 16.77876, 16.77876,
], np.float32)
KD = np.array([
    3.1559467, 3.1559467, 1.2792531, 3.1559467, 3.1559467, .90733415,
    1.2792531, 1.2792531, .90733415, 3.1559467, 3.1559467, .45366707,
    .45366707, .90733415, .90733415, .45366707, .45366707, .90733415,
    .90733415, .45366707, .45366707, .45366707, .45366707, .45366707,
    .45366707, .53407073, .53407073, .53407073, .53407073,
], np.float32)
EFFORT_LIMIT = np.array([
    139., 139., 88., 139., 139., 25., 88., 88., 25., 139., 139.,
    25., 25., 25., 25., 25., 25., 25., 25., 25., 25., 25., 25., 25.,
    25., 5., 5., 5., 5.,
], np.float32)
for _constant in (DEFAULT_Q, ACTION_SCALE, KP, KD, EFFORT_LIMIT):
    _constant.setflags(write=False)

ASSET_HASHES = {
    'model_encoder.onnx': '013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3',
    'model_decoder.onnx': 'c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed',
    'observation_config.yaml': '466d05947c78af6c76388adfb86e3a2a77b2a1d921a64883ed3d085ebf58de1b',
    'LICENSE': '24ab66be50d1aca4fc5e029ef76ce4ceaac6557ea21665caf4b140695a76ffee',
    'action_provider_sonic.py': '701b75f0effec0c28c215a813a10d70db0a33dbf01000c7f1c142d6a8a60568c',
    'policy_parameters.hpp': 'b9332adf07c2c9b75c9b1e0756e57c7a1c2a890d8bb0aa53c3f1905fb739b791',
}


def _vector(value, count, name):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (count,):
        raise ValueError(f'{name} must have shape ({count},), got {result.shape}')
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return result


def _quaternion(value):
    result = _vector(value, 4, 'quaternion')
    norm = np.linalg.norm(result)
    if norm < 1e-8:
        raise ValueError('quaternion has zero norm')
    return result / norm


def _multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v], np.float32)


def gravity_body(root_quat_wxyz):
    """World downward direction rotated into the measured body frame."""
    q = _quaternion(root_quat_wxyz)
    conjugate = q * np.array([1., -1., -1., -1.], np.float32)
    return _multiply(_multiply(conjugate, [0., 0., 0., -1.]), q)[1:]


def relative_anchor_rot6d(root_quat_wxyz, reference_root_quat_wxyz):
    """First two columns of R(body^-1 * reference), flattened row-major."""
    base, ref = _quaternion(root_quat_wxyz), _quaternion(reference_root_quat_wxyz)
    w, x, y, z = _multiply(base * np.array([1., -1., -1., -1.], np.float32), ref)
    return np.array([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*y+w*z),
                     1-2*(x*x+z*z), 2*(x*z-w*y), 2*(y*z+w*x)], np.float32)


def reorder_joints(values, source_names, target_names=JOINT_NAMES):
    """Reorder an explicit joint vector; duplicates and omissions are errors."""
    source, target = tuple(source_names), tuple(target_names)
    if (len(source) != 29 or len(target) != 29 or len(set(source)) != 29
            or len(set(target)) != 29 or set(source) != set(target)):
        raise ValueError('joint names must contain exactly the same 29 unique names')
    vector = _vector(values, 29, 'joint values')
    return vector[[source.index(name) for name in target]].copy()


def validate_joint_limits(q, limits):
    """Reject a target outside caller-supplied simulator limits; never clip it."""
    q = _vector(q, 29, 'joint target')
    ranges = np.asarray(limits, dtype=np.float64)
    if ranges.shape != (29, 2) or not np.isfinite(ranges).all() or np.any(ranges[:, 0] >= ranges[:, 1]):
        raise ValueError('joint limits must be finite ordered (29, 2) bounds in JOINT_NAMES order')
    bad = np.flatnonzero((q < ranges[:, 0]-1e-6) | (q > ranges[:, 1]+1e-6))
    if len(bad):
        raise ValueError('joint limit violation: ' + ', '.join(JOINT_NAMES[i] for i in bad))
    return q.copy()


def target_from_action(raw_action):
    """Preserve the released unbounded raw action and per-joint affine map."""
    raw = _vector(raw_action, 29, 'raw policy action')
    target = raw * ACTION_SCALE + DEFAULT_Q
    return _vector(target, 29, 'joint target').copy()


class SonicObservations:
    """Numerical preparation separated from model loading for inspectable inputs."""

    def __init__(self):
        self.reset()

    def reset(self, joint_q29=None, joint_dq29=None):
        # Match on_env_reset: measured q/dq seed all 10 proprio frames;
        # previous raw actions, angular velocity and gravity histories are zero.
        q = DEFAULT_Q if joint_q29 is None else _vector(joint_q29, 29, 'joint q29')
        dq = np.zeros(29, np.float32) if joint_dq29 is None else _vector(joint_dq29, 29, 'joint dq29')
        self.q_history = np.tile(q-DEFAULT_Q, (10, 1))
        self.dq_history = np.tile(dq, (10, 1))
        self.omega_history = np.zeros((10, 3), np.float32)
        self.gravity_history = np.zeros((10, 3), np.float32)
        self.action_history = np.zeros((10, 29), np.float32)

    def update(self, joint_q29, joint_dq29, root_quat_wxyz, omega_body,
               reference_q29, reference_dq29, reference_root_quat_wxyz):
        q, dq = _vector(joint_q29, 29, 'joint q29'), _vector(joint_dq29, 29, 'joint dq29')
        ref = _vector(reference_q29, 29, 'reference q29')
        ref_dq = _vector(reference_dq29, 29, 'reference dq29')
        omega = _vector(omega_body, 3, 'body angular velocity')
        gravity = gravity_body(root_quat_wxyz)
        anchor = relative_anchor_rot6d(root_quat_wxyz, reference_root_quat_wxyz)
        for field, value in (('q_history', q-DEFAULT_Q), ('dq_history', dq),
                             ('omega_history', omega), ('gravity_history', gravity)):
            buffer = np.roll(getattr(self, field), -1, axis=0)
            buffer[-1] = value
            setattr(self, field, buffer)
        # Joint29 mode's latest command is repeated as the near-future window.
        # Root-z and all inactive modal fields remain exactly zero.
        return np.concatenate([
            np.zeros(4, np.float32), np.tile(ref, 10), np.tile(ref_dq, 10),
            np.zeros(11, np.float32), anchor, np.tile(anchor, 10),
            np.zeros(1101, np.float32),
        ])[None].astype(np.float32)

    def decoder_input(self, latent):
        token = np.asarray(latent, dtype=np.float32)
        if token.shape != (1, 64) or not np.isfinite(token).all():
            raise ValueError('encoder latent must be finite with shape (1, 64)')
        return np.concatenate([token[0], self.omega_history.ravel(), self.q_history.ravel(),
            self.dq_history.ravel(), self.action_history.ravel(), self.gravity_history.ravel()
        ])[None].astype(np.float32)

    def commit_action(self, raw_action):
        raw = _vector(raw_action, 29, 'raw policy action')
        self.action_history = np.roll(self.action_history, -1, axis=0)
        self.action_history[-1] = raw


def verify_assets(asset_dir):
    verified = {}
    for name, expected in ASSET_HASHES.items():
        path = Path(asset_dir) / name
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                hasher.update(block)
        actual = hasher.hexdigest()
        if actual != expected:
            raise ValueError(f'asset SHA256 mismatch: {name}')
        verified[name] = {'sha256': actual, 'bytes': path.stat().st_size}
    return verified


class SonicPolicy:
    """Hash-checked CPU ONNX policy, one call per 50 Hz control tick.

    Pass MuJoCo joint limits (29x2, JOINT_NAMES order) for rejecting invalid
    references and output targets. None leaves that check to the scene; targets
    are never silently clipped. Reinitialize/reset after any inference failure.
    """

    def __init__(self, asset_dir, *, joint_limits=None):
        self.asset_dir = Path(asset_dir)
        self.assets = verify_assets(self.asset_dir)
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(self.asset_dir/'model_encoder.onnx'),
            sess_options=options, providers=['CPUExecutionProvider'])
        self.decoder = ort.InferenceSession(str(self.asset_dir/'model_decoder.onnx'),
            sess_options=options, providers=['CPUExecutionProvider'])
        for label, session, size, output_size in (
                ('encoder', self.encoder, 1762, 64), ('decoder', self.decoder, 994, 29)):
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if (len(inputs) != 1 or inputs[0].shape != [1, size]
                    or inputs[0].type != 'tensor(float)' or len(outputs) != 1
                    or outputs[0].shape != [1, output_size]):
                raise ValueError(f'Unexpected released SONIC {label} interface')
            if session.get_providers() != ['CPUExecutionProvider']:
                raise ValueError(f'{label} is not running exclusively on CPU')
        self.joint_limits = None if joint_limits is None else np.asarray(joint_limits).copy()
        if self.joint_limits is not None:
            validate_joint_limits(DEFAULT_Q, self.joint_limits)
        self.observations = SonicObservations()
        self.reset()

    def reset(self, joint_q29=None, joint_dq29=None):
        self.observations.reset(joint_q29, joint_dq29)
        self._needs_seed = joint_q29 is None
        self._failed = False
        self.calls = self.encoder_calls = self.decoder_calls = 0
        self.last_encoder_input = self.last_decoder_input = None
        self.last_raw_action = self.last_target = None

    def step(self, joint_q29, joint_dq29, root_quat_wxyz, omega_body,
             reference_q29, reference_dq29, reference_root_quat_wxyz):
        if self._failed:
            raise RuntimeError('SONIC previous call failed; explicit reset required')
        try:
            if self.joint_limits is not None:
                validate_joint_limits(reference_q29, self.joint_limits)
            if self._needs_seed:
                self.observations.reset(joint_q29, joint_dq29)
                self._needs_seed = False
            encoder_input = self.observations.update(joint_q29, joint_dq29, root_quat_wxyz,
                omega_body, reference_q29, reference_dq29, reference_root_quat_wxyz)
            if encoder_input.shape != (1, 1762):
                raise ValueError('encoder input must have shape (1, 1762)')
            self.last_encoder_input = encoder_input.copy()
            encoded = self.encoder.run(None, {self.encoder.get_inputs()[0].name: encoder_input})
            self.encoder_calls += 1
            if len(encoded) != 1:
                raise ValueError('encoder must return exactly one latent')
            decoder_input = self.observations.decoder_input(encoded[0])
            self.last_decoder_input = decoder_input.copy()
            decoded = self.decoder.run(None, {self.decoder.get_inputs()[0].name: decoder_input})
            self.decoder_calls += 1
            if len(decoded) != 1 or np.shape(decoded[0]) != (1, 29):
                raise ValueError('decoder action must have shape (1, 29)')
            raw = _vector(decoded[0][0], 29, 'raw policy action')
            target = target_from_action(raw)
            if self.joint_limits is not None:
                validate_joint_limits(target, self.joint_limits)
            self.observations.commit_action(raw)
            self.last_raw_action, self.last_target = raw.copy(), target.copy()
            self.calls += 1
            return target
        except Exception:
            self._failed = True
            raise
