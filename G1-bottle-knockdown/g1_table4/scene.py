"""Actual floating-base G1, physical hands/objects and robot-camera RGB-D.

Target truth is confined to the evaluator. Runtime reference execution writes
actuator controls only; all robot/object achieved state comes from mj_step.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / 'G1-box-transfer/assets/menagerie/unitree_g1'
DT = .002
# Simulated RGB-D camera with a fixed mount on the G1 torso.
CAMERA_MOUNT = (.12, 0., .20)
CAMERA_DOWN_DEG = 15.
CAMERA_FOVY_DEG = 110.


def development_layout(task):
    if task not in ('box', 'bottle'):
        raise ValueError('Unknown task')
    return {'layout_id': f'development_{task}_00', 'split': 'development',
            'task': task, 'target_xy': [.36, 0.] if task == 'box' else [.43, -.16],
            'object_width': .16 if task == 'box' else .065,
            'object_height': .16 if task == 'box' else .20,
            'object_mass': .35 if task == 'box' else .12,
            'friction': .8, 'support_height': .42 if task == 'box' else 1.0,
            'goal_xy': [.60, 0.]}


def formal_layouts(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for task in ('box', 'bottle'):
        for i in range(10):
            row = development_layout(task)
            row.update(layout_id=f'g1_{task}_{i:02d}', split='formal')
            row['target_xy'] = [float(rng.uniform(.30, .42)), float(rng.uniform(-.065, .065))] if task == 'box' else [float(rng.uniform(.36, .51)), float(rng.uniform(-.21, .21))]
            row['object_width'] = float(rng.uniform(.14, .18) if task == 'box' else rng.uniform(.055, .08))
            row['object_height'] = row['object_width'] if task == 'box' else float(rng.uniform(.18, .23))
            row['object_mass'] = float(rng.uniform(.25, .55) if task == 'box' else rng.uniform(.08, .20))
            row['friction'] = float(rng.uniform(.6, .95))
            if task == 'bottle':
                row['support_height'] = float(rng.uniform(.92, 1.08))
            rows.append(row)
    return rows


def localize_target(rgb, depth, camera, task):
    """Visible colored surface estimate, without simulator handles or segmentation.

    Coordinates use calibrated MuJoCo camera x-right/y-up/z-back axes. The caller
    may apply an explicitly declared shape prior; this function returns measured
    visible surface points, not invented full-object center or exact dimensions.
    """
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError('RGB and measured depth dimensions differ')
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    low, high = ((5, 130, 35), (27, 255, 255)) if task == 'box' else ((98, 120, 35), (128, 255, 255))
    mask = cv2.inRange(hsv, low, high)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    output = {'visible': False, 'source': 'current_rgb_depth', 'pixel_count': 0}
    if count <= 1:
        return output
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where((labels == largest) & np.isfinite(depth) & (depth > 0) & (depth < 5.))
    if len(xs) < 64:
        return output
    k = np.asarray(camera['intrinsic'])
    d = depth[ys, xs]
    points_camera = np.c_[(xs-k[0, 2])*d/k[0, 0], -(ys-k[1, 2])*d/k[1, 1], -d]
    points = points_camera @ np.asarray(camera['rotation']).T + np.asarray(camera['position'])
    output.update(visible=True, pixel_count=len(xs), bbox=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                  surface_position=np.median(points, axis=0).tolist(),
                  surface_bounds=np.quantile(points, [.02, .98], axis=0).tolist())
    return output


def _look_axes(position, target):
    back = np.asarray(position, dtype=float) - target
    back /= np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return ' '.join(map(str, np.r_[right, up]))


class G1Episode:
    def __init__(self, layout, *, render=True, width=640, height=480, limit_s=60., stop_on_success=True):
        self.layout = deepcopy(layout)
        self.task = layout['task']
        self.width, self.height = width, height
        self.limit_s = float(limit_s)
        self.stop_on_success = bool(stop_on_success)
        root = ET.parse(ASSETS / 'g1_with_hands.xml').getroot()
        root.find('compiler').set('meshdir', str(ASSETS / 'assets'))
        root.find('option').set('timestep', str(DT))
        self.initial_qpos = np.array([float(v) for v in root.find('keyframe/key').get('qpos').split()])
        root.remove(root.find('keyframe'))
        actuators = root.find('actuator')
        self.body_joint_names = tuple(a.get('joint') for a in actuators if '_hand_' not in a.get('joint'))
        self.hand_joint_names = tuple(a.get('joint') for a in actuators if '_hand_' in a.get('joint'))
        from .sonic import JOINT_NAMES, EFFORT_LIMIT
        efforts, asset_efforts = [], []
        for node in list(actuators):
            if node.get('joint') in self.body_joint_names:
                asset_efforts.append(float(node.get('forcerange').split()[1]))
                limit = float(EFFORT_LIMIT[JOINT_NAMES.index(node.get('joint'))])
                efforts.append(limit)
                attributes = {'name': node.get('name'), 'joint': node.get('joint'),
                              'ctrllimited': 'true', 'ctrlrange': f'{-limit} {limit}'}
                actuators.remove(node)
                ET.SubElement(actuators, 'motor', attributes)
        self.effort_limits = np.asarray(efforts)
        self.asset_effort_limits = np.asarray(asset_efforts)
        visual = ET.SubElement(root, 'visual')
        ET.SubElement(visual, 'global', offwidth=str(width), offheight=str(height))
        ET.SubElement(visual, 'headlight', ambient='.4 .4 .4', diffuse='.6 .6 .6')
        world = root.find('worldbody')
        ET.SubElement(world, 'light', pos='0 -2 3', dir='0 0 -1', diffuse='.7 .7 .7')
        ET.SubElement(world, 'geom', name='floor', type='plane', size='3 3 .1', rgba='.70 .73 .73 1', friction='.8 .01 .001')
        torso = root.find(".//body[@name='torso_link']")
        angle = math.radians(CAMERA_DOWN_DEG)
        ET.SubElement(torso, 'camera', name='g1_rgbd', pos=' '.join(map(str, CAMERA_MOUNT)),
                      xyaxes=f'0 -1 0 {math.sin(angle)} 0 {math.cos(angle)}', fovy=str(CAMERA_FOVY_DEG))
        ET.SubElement(world, 'camera', name='overview', pos='2.0 -2.5 1.6',
                      xyaxes=_look_axes([2., -2.5, 1.6], np.array([.20, 0., .65])), fovy='48')
        for side in ('left', 'right'):
            palm = root.find(f".//body[@name='{side}_wrist_yaw_link']")
            ET.SubElement(palm, 'site', name=f'{side}_palm_center', pos='.08 0 0', size='.008')
            foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
            ET.SubElement(foot, 'site', name=f'{side}_sole', pos='.035 0 -.035', size='.006')
        x, y = layout['target_xy']
        w, h = layout['object_width'], layout['object_height']
        support = layout['support_height']
        if self.task == 'box':
            gx, gy = layout['goal_xy']
            # A real tabletop with legs rather than a solid pedestal intersecting
            # a floor box. The destination and original box dimensions stay fixed.
            ET.SubElement(world, 'geom', name='task_support', type='box', pos=f'{gx} {gy} {support-.025}',
                          size='.18 .26 .025', rgba='.46 .35 .24 1', friction='.8 .01 .001')
            for dx in (-.145, .145):
                for dy in (-.225, .225):
                    ET.SubElement(world, 'geom', type='box', pos=f'{gx+dx} {gy+dy} {(support-.05)/2}',
                                  size=f'.018 .018 {(support-.05)/2}', rgba='.35 .35 .34 1')
            ET.SubElement(world, 'geom', name='goal_marker', type='box', contype='0', conaffinity='0',
                          pos=f'{gx} {gy} {support+.001}', size='.15 .20 .001', rgba='.20 .56 .30 .5')
            z = h/2 + .001
        else:
            ET.SubElement(world, 'geom', name='task_support', type='box', pos=f'{x} {y} {support-.025}',
                          size='.09 .09 .025', rgba='.46 .35 .24 1', friction='.8 .01 .001')
            ET.SubElement(world, 'geom', type='box', pos=f'{x} {y} {(support-.05)/2}',
                          size=f'.025 .025 {(support-.05)/2}', rgba='.5 .52 .5 1')
            z = support + h/2 + .001
        body = ET.SubElement(world, 'body', name='target_object', pos=f'{x} {y} {z}')
        ET.SubElement(body, 'freejoint', name='object_free')
        ET.SubElement(body, 'geom', name='target_collision', type='box' if self.task == 'box' else 'cylinder',
                      size=f'{w/2} {w/2} {h/2}' if self.task == 'box' else f'{w/2} {h/2}',
                      mass=str(layout['object_mass']), friction=f"{layout['friction']} .01 .001",
                      rgba='.95 .34 .025 1' if self.task == 'box' else '.025 .20 .90 1',
                      condim='4', solref='.006 1')
        self.xml = ET.tostring(root, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        # Reset is the only place where achieved object/robot qpos is assigned.
        self.data.qpos[:len(self.initial_qpos)] = self.initial_qpos
        self._body_ids = np.array([self.model.joint(n).id for n in self.body_joint_names])
        self.body_qadr = self.model.jnt_qposadr[self._body_ids]
        self.body_vadr = self.model.jnt_dofadr[self._body_ids]
        self.body_actuators = np.array([self.model.actuator(n).id for n in self.body_joint_names])
        self.hand_actuators = np.array([self.model.actuator(n).id for n in self.hand_joint_names])
        self.hand_qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.hand_joint_names])
        self.hand_open = self.data.qpos[self.hand_qadr].copy()
        self.hand_targets = self.hand_open.copy()
        self._object_id = self.model.body('target_object').id
        self._object_geom = self.model.geom('target_collision').id
        self._support_geom = self.model.geom('task_support').id
        self._oq = self.model.jnt_qposadr[self.model.joint('object_free').id]
        self._ov = self.model.jnt_dofadr[self.model.joint('object_free').id]
        self._palm_bodies = {side: self.model.body(f'{side}_wrist_yaw_link').id for side in ('left', 'right')}
        self._hand_geoms = {side: set() for side in ('left', 'right')}
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            for side, palm_id in self._palm_bodies.items():
                node = bid
                while node and node != palm_id:
                    node = int(self.model.body_parentid[node])
                if node == palm_id:
                    self._hand_geoms[side].add(gid)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width) if render else None
        self.controller = None
        self.view_pitch = None
        self.controller_name = 'not_connected'
        self.physics_steps = 0
        self._success = self._fall = self._invalid = False
        self._lifted = self._both_contact = self._tool_contact = False
        self._dwell = 0.
        self._first_success = None
        self.trace = []
        self.terminal = {}
        mujoco.mj_forward(self.model, self.data)

    @property
    def body_q(self):
        return self.data.qpos[self.body_qadr].copy()

    @property
    def body_dq(self):
        return self.data.qvel[self.body_vadr].copy()

    def connect_sonic(self, policy):
        from .sonic import JOINT_NAMES, KP, KD
        self.controller = policy
        self._to_sonic = np.array([self.body_joint_names.index(n) for n in JOINT_NAMES])
        self._from_sonic = np.argsort(self._to_sonic)
        self._kp, self._kd = KP[self._from_sonic], KD[self._from_sonic]
        policy.reset()
        self.controller_name = 'frozen_SONIC_ONNX'

    def _contacts(self):
        hands = set()
        support = False
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self._object_geom not in pair:
                continue
            other = next(iter(pair - {self._object_geom}), -1)
            support |= other == self._support_geom
            for side, geoms in self._hand_geoms.items():
                if other in geoms:
                    hands.add(side)
        return hands, bool(support)

    def _evaluate(self):
        hands, support = self._contacts()
        p = self.data.qpos[self._oq:self._oq+3]
        root_rotation = self.data.xmat[self.model.body('pelvis').id].reshape(3, 3)
        tilt = math.degrees(math.acos(float(np.clip(root_rotation[2, 2], -1., 1.))))
        self._fall = bool(self._fall or tilt > 65. or self.data.qpos[2] < .22)
        self._invalid |= not np.isfinite(self.data.qpos).all() or bool(np.any(self.data.warning.number))
        self._tool_contact |= bool(hands)
        self._both_contact |= len(hands) == 2
        if self.task == 'box':
            rot = self.data.xmat[self._object_id].reshape(3, 3)
            extent = abs(rot) @ np.full(3, self.layout['object_width']/2)
            bottom = p[2] - extent[2]
            self._lifted = bool(self._lifted or bottom > .08)
            inside = np.all(np.abs(p[:2]-self.layout['goal_xy'])+extent[:2] <= [.15, .20])
            vel = self.data.qvel[self._ov:self._ov+6]
            settled = np.linalg.norm(vel[:3]) < .07 and np.linalg.norm(vel[3:]) < .6
            valid = not hands and support and inside and abs(bottom-self.layout['support_height']) < .025 and settled and self._lifted and self._both_contact
            self.terminal = {'bottom_m': float(bottom), 'inside_goal': bool(inside), 'support': support,
                             'lifted': self._lifted, 'bilateral_contact': self._both_contact, 'released': not hands}
            required_dwell = 1.
        else:
            left = not support and p[2] < self.layout['support_height'] - .08
            valid = left and self._tool_contact
            self.terminal = {'left_support': bool(left), 'hand_contact': self._tool_contact}
            required_dwell = .5
        self._dwell = self._dwell+DT if valid else 0.
        if self._dwell >= required_dwell and not self._fall and not self._invalid and not self._success:
            self._success = True
            self._first_success = float(self.data.time)
        if self.physics_steps % 50 == 0:
            self.trace.append({'time_s': float(self.data.time), 'root': self.data.qpos[:7].tolist(),
                               'body_q': self.body_q.tolist(), 'body_dq': self.body_dq.tolist(),
                               'object_pose_evaluator_only': self.data.qpos[self._oq:self._oq+7].tolist(),
                               'hands_contact': sorted(hands), 'tilt_deg': tilt,
                               'actuator_force_max': float(np.max(np.abs(self.data.actuator_force)))})

    def physics_tick(self, target_q, *, kp, kd):
        target_q = np.asarray(target_q)
        if target_q.shape != (29,) or not np.isfinite(target_q).all():
            raise ValueError('Expected 29 finite named G1 motor position targets')
        tau = np.asarray(kp)*(target_q-self.body_q) - np.asarray(kd)*self.body_dq
        if self.view_pitch is not None:
            # During active viewing only, track waist pitch at 500 Hz with
            # robot gravity/Coriolis compensation and the original torque cap.
            i = self.body_joint_names.index('waist_pitch_joint')
            tau[i] = (self.data.qfrc_bias[self.body_vadr[i]]
                      + 220.*(self.view_pitch-self.body_q[i]) - (20.+kd[i])*self.body_dq[i])
        self.data.ctrl[self.body_actuators] = np.clip(tau, -self.effort_limits, self.effort_limits)
        self.data.ctrl[self.hand_actuators] = self.hand_targets
        mujoco.mj_step(self.model, self.data)
        # mj_step integrates qpos after its forward pass. Refresh the endpoint
        # before measuring contacts/cameras so logged step N really depicts N.
        mujoco.mj_forward(self.model, self.data)
        self.physics_steps += 1
        self._evaluate()

    def policy_tick(self, reference_q, reference_dq=None, root_quat=None):
        if self.controller is None:
            raise RuntimeError('No frozen whole-body controller is connected')
        order = self._to_sonic
        ref = np.asarray(reference_q)
        dq = np.zeros(29) if reference_dq is None else np.asarray(reference_dq)
        root_quat = [1., 0., 0., 0.] if root_quat is None else root_quat
        # MuJoCo free-joint rotational velocity is expressed in the local frame.
        target = self.controller.step(self.body_q[order], self.body_dq[order],
                    self.data.qpos[3:7].copy(), self.data.qvel[3:6].copy(),
                    ref[order], dq[order], np.asarray(root_quat))
        target = np.asarray(target)[self._from_sonic]
        for _ in range(10):
            if self.done:
                break
            self.physics_tick(target, kp=self._kp, kd=self._kd)
        return target

    @property
    def done(self):
        return (self.stop_on_success and self._success) or self._fall or self._invalid or self.data.time >= self.limit_s

    def camera(self, view='g1_rgbd'):
        cid = self.model.camera(view).id
        focal = .5*self.height/math.tan(math.radians(self.model.cam_fovy[cid]/2))
        return {'intrinsic': [[focal, 0., self.width/2], [0., focal, self.height/2], [0., 0., 1.]],
                'position': self.data.cam_xpos[cid].tolist(),
                'rotation': self.data.cam_xmat[cid].reshape(3, 3).tolist()}

    def render(self, view='g1_rgbd'):
        if self.renderer is None:
            raise RuntimeError('Rendering disabled')
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=view)
        return self.renderer.render().copy()

    def observe(self):
        rgb = self.render()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera='g1_rgbd')
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        camera = self.camera()
        return {'rgb': rgb, 'depth': depth, 'camera': camera,
                'target_measurement': localize_target(rgb, depth, camera, self.task),
                'proprioception': {'joint_names': list(self.body_joint_names), 'joint_q': self.body_q.tolist(),
                                  'joint_dq': self.body_dq.tolist(), 'root_quat_wxyz': self.data.qpos[3:7].tolist()},
                'time_s': float(self.data.time), 'physics_step': self.physics_steps}

    def result(self):
        return {'task_success': self._success, 'fall': self._fall, 'invalid': self._invalid,
                'sim_time_s': float(self.data.time), 'physics_steps': self.physics_steps,
                'first_success_time_s': self._first_success, 'controller': self.controller_name,
                'stop_on_success': self.stop_on_success,
                'effort_limit_source': 'pinned SONIC new-motor revision, mapped by joint name',
                'scope': 'free-base articulated G1 with physical hand and object contacts',
                'terminal': deepcopy(self.terminal), 'trajectory': deepcopy(self.trace)}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
