"""Explicit upper-body PD/gravity assist; frozen SONIC still drives the legs.

This is a new software controller mode, not unchanged whole-body SONIC output.
Physical references retain original joint limits. Internal virtual PD targets
express robot-only gravity feedforward through the existing bounded actuators.
"""
import mujoco
import numpy as np

from g1_table4.reference import RobotReference
from g1_table4.sonic import JOINT_NAMES, KP, KD

SERVO_VERSION = 'sonic_legs_upper_pd_gravity_v1'


class UpperBodyServo:
    def __init__(self, joint_names, hand_names, *, include_arms, activated_at):
        self.names, self.hand_names = tuple(joint_names), tuple(hand_names)
        if len(self.names) != 29 or set(self.names) != set(JOINT_NAMES):
            raise ValueError('Expected the original complete named body29')
        self.robot = RobotReference()
        self.order = [self.names.index(n) for n in self.robot.joint_names]
        self.hand_adr = [self.robot.model.joint(n).qposadr[0] for n in self.hand_names]
        if len(self.hand_adr) != 14 or len(set(self.hand_names)) != 14:
            raise ValueError('Expected the original complete named hand14')
        self.mask = np.array([n.startswith('waist_') or (include_arms and any(
            p in n for p in ('shoulder', 'elbow', 'wrist'))) for n in self.names])
        self.kp = KP[[JOINT_NAMES.index(n) for n in self.names]].astype(float)
        self.kd = KD[[JOINT_NAMES.index(n) for n in self.names]].astype(float)
        self.ranges = np.array([self.robot.model.joint(n).range for n in self.names])
        self.dofs = np.array([self.robot.model.joint(n).dofadr[0] for n in self.names])
        self.activated_at = float(activated_at)
        self.reference, self.reference_dq, self.last = None, None, None
        self.include_arms = bool(include_arms)

    def set_reference(self, reference_q, reference_dq):
        q, dq = np.asarray(reference_q, dtype=float), np.asarray(reference_dq, dtype=float)
        if q.shape != (29,) or dq.shape != (29,) or not np.isfinite([q, dq]).all():
            raise ValueError('Expected finite body29 references')
        if np.any(q < self.ranges[:, 0]-1e-6) or np.any(q > self.ranges[:, 1]+1e-6):
            raise ValueError('Physical reference exceeds an original joint limit')
        self.reference, self.reference_dq = q.copy(), dq.copy()

    def motor_targets(self, decoded, current_q, quaternion, current_hand, *, time_s):
        target, q = np.asarray(decoded, dtype=float), np.asarray(current_q, dtype=float)
        hand, quat = np.asarray(current_hand, dtype=float), np.asarray(quaternion, dtype=float)
        if (target.shape != (29,) or q.shape != (29,) or hand.shape != (14,) or
            quat.shape != (4,) or not all(np.isfinite(v).all() for v in (target, q, hand, quat)) or
            not np.isfinite(time_s) or abs(np.linalg.norm(quat)-1.) > 1e-4):
            raise ValueError('Expected finite current robot proprioception and unit IMU')
        if self.reference is None:
            raise RuntimeError('A current issued physical reference is required')
        self.robot.set_measured(np.r_[np.zeros(3), quat], q[self.order])
        self.robot.data.qpos[self.hand_adr] = hand
        self.robot.data.qvel[:] = 0.
        mujoco.mj_forward(self.robot.model, self.robot.data)
        gravity = self.robot.data.qfrc_bias[self.dofs].copy()
        alpha = float(np.clip(time_s-self.activated_at, 0., 1.))
        virtual = self.reference + (gravity+self.kd*self.reference_dq)/self.kp
        result = target.copy()
        result[self.mask] += alpha*(virtual[self.mask]-target[self.mask])
        self.last = {'version': SERVO_VERSION, 'blend_fraction': alpha,
            'controlled_joint_names': [n for n, selected in zip(self.names, self.mask) if selected],
            'physical_reference': self.reference[self.mask].tolist(),
            'robot_gravity_nm': gravity[self.mask].tolist(),
            'virtual_pd_target': result[self.mask].tolist(),
            'actual_joint_q_before': q[self.mask].tolist(),
            'lower_motor_targets_modified': False}
        return result
