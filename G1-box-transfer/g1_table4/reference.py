"""Robot-only whole-body FK/IK for proposed joint references, never task truth."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

from .scene import ASSETS


def interpolate_reference(start, end, duration, *, hz=50., max_speed=1.5):
    start, end = np.asarray(start), np.asarray(end)
    if start.shape != (29,) or end.shape != (29,) or not np.isfinite([start, end]).all():
        raise ValueError('Expected finite joint29 references')
    # Smooth cubic easing has maximum derivative 1.5; extend duration to respect it.
    duration = max(float(duration), 1.5*float(np.max(np.abs(end-start)))/max_speed)
    ticks = max(1, int(np.ceil(duration*hz)))
    t = np.arange(1, ticks+1)/ticks
    return start[None, :] + (3*t*t-2*t*t*t)[:, None]*(end-start)[None, :]


class RobotReference:
    def __init__(self):
        root = ET.parse(ASSETS/'g1_with_hands.xml').getroot()
        root.find('compiler').set('meshdir', str(ASSETS/'assets'))
        self.joint_names = tuple(a.get('joint') for a in root.find('actuator') if '_hand_' not in a.get('joint'))
        for side in ('left', 'right'):
            palm = root.find(f".//body[@name='{side}_wrist_yaw_link']")
            ET.SubElement(palm, 'site', name=f'{side}_palm_center', pos='.08 0 0', size='.008')
            foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
            ET.SubElement(foot, 'site', name=f'{side}_sole', pos='.035 0 -.035', size='.006')
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.jids = np.array([self.model.joint(n).id for n in self.joint_names])
        self.qadr = self.model.jnt_qposadr[self.jids]
        self.vadr = self.model.jnt_dofadr[self.jids]
        self.cols = np.r_[np.arange(6), self.vadr]
        from .sonic import JOINT_NAMES, DEFAULT_Q
        self.data.qpos[self.qadr] = [DEFAULT_Q[JOINT_NAMES.index(n)] for n in self.joint_names]
        mujoco.mj_forward(self.model, self.data)
        soles = self.foot_positions()
        self.data.qpos[2] += -.0018 - min(p[2] for p in soles.values())
        self.stand = self.data.qpos.copy()
        self.nominal = self.data.qpos[self.qadr].copy()
        mujoco.mj_forward(self.model, self.data)
        self.feet = self.foot_positions()
        self.foot_rotations = {s: self.data.site_xmat[self.model.site(f'{s}_sole').id].reshape(3, 3).copy() for s in self.feet}
        self.com_xy = self.data.subtree_com[self.model.body('pelvis').id, :2].copy()

    def foot_positions(self):
        return {s: self.data.site_xpos[self.model.site(f'{s}_sole').id].copy() for s in ('left', 'right')}

    def palm_positions(self):
        return {s: self.data.site_xpos[self.model.site(f'{s}_palm_center').id].copy() for s in ('left', 'right')}

    def set_measured(self, root_pose, joint_q):
        """Initialize planning from robot proprioception, without any object input."""
        self.data.qpos[:7] = root_pose
        self.data.qpos[self.qadr] = joint_q
        self.data.qvel[:] = 0.
        mujoco.mj_forward(self.model, self.data)

    def _nonhand_contacts(self):
        """Exclude intended same-hand finger/palm contact, retain limb collisions."""
        for contact in self.data.contact:
            bids = [int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            names = [self.model.body(b).name for b in bids]
            same_hand = any(all(n.startswith(side+'_hand_') or n == side+'_wrist_yaw_link' for n in names)
                            for side in ('left', 'right'))
            if not same_hand:
                yield contact, bids, names

    def pose_diagnostics(self):
        collisions = [{'bodies': names, 'penetration_m': max(0., -float(contact.dist))}
                      for contact, _, names in self._nonhand_contacts() if contact.dist < 0.]
        maximum = max((r['penetration_m'] for r in collisions), default=0.)
        return {'collision_free': maximum <= .005, 'maximum_self_penetration_m': maximum,
                'self_contacts': collisions}

    def solve(self, *, palms=None, palm_rotations=None, pelvis_height=None, waist_pitch=None,
              iterations=140, avoid_self_collisions=False, hold_unused_arm=False, com_weight=5.,waist_weight=2.,task_weights=None):
        palms = {} if palms is None else palms
        palm_rotations = {} if palm_rotations is None else palm_rotations
        pelvis_height = float(self.data.qpos[2]) if pelvis_height is None else float(pelvis_height)
        start_q = self.data.qpos[self.qadr].copy()
        weights={'foot_translation':35.,'foot_rotation':5.,'palm_translation':15.,
                 'palm_rotation':1.,'pelvis_z':6.,'pelvis_rotation':4.}
        if task_weights is not None:
            if set(task_weights)-set(weights)or any(not np.isfinite(v)or v<=0. for v in task_weights.values()):
                raise ValueError('IK task weights must be recognized positive finite values')
            weights.update(task_weights)
        held = [i for i, n in enumerate(self.joint_names) if any(
            n.startswith(side+'_') and side not in palms and
            any(part in n for part in ('shoulder', 'elbow', 'wrist'))
            for side in ('left', 'right'))] if palms and hold_unused_arm else []
        pelvis_id = self.model.body('pelvis').id
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        lower, upper = self.model.jnt_range[self.jids].T
        lower = lower.copy()
        # The straight-leg seed is singular. Keep the anatomical knee-flexion
        # branch instead of projecting a hyperextension solution onto its bound.
        for side in ('left', 'right'):
            lower[self.joint_names.index(f'{side}_knee_joint')] = .01
        for _ in range(iterations):
            mujoco.mj_forward(self.model, self.data)
            matrices, errors = [], []

            def site_target(name, position, rotation, pw, rw):
                sid = self.model.site(name).id
                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, sid)
                matrices.append(pw*jacp[:, self.cols].copy())
                errors.append(pw*(np.asarray(position)-self.data.site_xpos[sid]))
                if rotation is not None:
                    current = self.data.site_xmat[sid].reshape(3, 3)
                    error = Rotation.from_matrix(np.asarray(rotation)@current.T).as_rotvec()
                    matrices.append(rw*jacr[:, self.cols].copy())
                    errors.append(rw*error)

            for side in self.feet:
                site_target(f'{side}_sole', self.feet[side], self.foot_rotations[side], weights['foot_translation'], weights['foot_rotation'])
            for side, point in palms.items():
                site_target(f'{side}_palm_center', point, palm_rotations.get(side), weights['palm_translation'], weights['palm_rotation'])
            mujoco.mj_jacSubtreeCom(self.model, self.data, jacp, pelvis_id)
            matrices.append(com_weight*jacp[:2, self.cols].copy())
            errors.append(com_weight*(self.com_xy-self.data.subtree_com[pelvis_id, :2]))
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, pelvis_id)
            matrices.extend([weights['pelvis_z']*jacp[2:3, self.cols].copy(), weights['pelvis_rotation']*jacr[:, self.cols].copy()])
            root_error = Rotation.from_quat(self.data.qpos[[4, 5, 6, 3]]).inv().as_rotvec()
            errors.extend([np.array([weights['pelvis_z']*(pelvis_height-self.data.qpos[2])]), weights['pelvis_rotation']*root_error])
            posture = np.zeros((29, len(self.cols)))
            posture[:, 6:] = np.eye(29)*.08
            matrices.append(posture)
            errors.append(.08*(self.nominal-self.data.qpos[self.qadr]))
            if held:
                hold = np.zeros((len(held), len(self.cols)))
                hold[np.arange(len(held)), np.asarray(held)+6] = 25.
                matrices.append(hold)
                errors.append(25.*(start_q[held]-self.data.qpos[self.qadr[held]]))
            if waist_pitch is not None:
                wi = self.joint_names.index('waist_pitch_joint')
                row = np.zeros((1, len(self.cols)))
                row[0, 6+wi] = waist_weight
                matrices.append(row)
                errors.append(np.array([waist_weight*(waist_pitch-self.data.qpos[self.qadr[wi]])]))
            # Resolve collision constraints in the same robot-only model as IK.
            # Contact normals point from geom1 to geom2; separating relative body
            # motion increases signed distance. No scene/object truth is used.
            for contact, bids, _ in self._nonhand_contacts():
                if not avoid_self_collisions or contact.dist >= .003:
                    continue
                j1 = np.zeros((3, self.model.nv))
                j2 = np.zeros_like(j1)
                mujoco.mj_jac(self.model, self.data, j1, None, contact.pos, bids[0])
                mujoco.mj_jac(self.model, self.data, j2, None, contact.pos, bids[1])
                row = (contact.frame[:3]@(j2-j1))[self.cols]
                matrices.append((50.*row)[None])
                errors.append(np.array([50.*(.003-float(contact.dist))]))
            a = np.vstack(matrices)
            b = np.concatenate(errors)
            lo = np.full(len(self.cols), -.12)
            hi = np.full(len(self.cols), .12)
            lo[6:] = np.maximum(lo[6:], lower+.002-self.data.qpos[self.qadr])
            hi[6:] = np.minimum(hi[6:], upper-.002-self.data.qpos[self.qadr])
            step = lsq_linear(np.vstack([a, np.eye(len(self.cols))*.0775]),
                              np.r_[b, np.zeros(len(self.cols))], bounds=(lo, hi),
                              tol=1e-7, max_iter=80).x
            maximum = np.max(np.abs(step))
            velocity = np.zeros(self.model.nv)
            velocity[self.cols] = step
            mujoco.mj_integratePos(self.model, self.data.qpos, velocity, 1.)
            self.data.qpos[self.qadr] = np.clip(self.data.qpos[self.qadr], lower+.002, upper-.002)
            if maximum < 1e-5:
                break
        mujoco.mj_forward(self.model, self.data)
        actual_palms = self.palm_positions()
        error = max((float(np.linalg.norm(actual_palms[s]-p)) for s, p in palms.items()), default=0.)
        foot_error = max(float(np.linalg.norm(self.foot_positions()[s]-self.feet[s])) for s in self.feet)
        collision = self.pose_diagnostics()
        return {'joint_q': self.data.qpos[self.qadr].copy(), 'planned_root_pose': self.data.qpos[:7].copy(),
                'com_error_m':float(np.linalg.norm(self.data.subtree_com[pelvis_id,:2]-self.com_xy)),
                'position_error_m': error, 'foot_error_m': foot_error,
                'feasible': error < .025 and foot_error < .008 and collision['collision_free'],
                **collision,
                'palms': actual_palms, 'pelvis_height': float(self.data.qpos[2])}
