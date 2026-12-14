"""Bounded intentions through frozen SONIC and actual free-base MuJoCo physics."""
from pathlib import Path
from copy import deepcopy
import json
import subprocess

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from g1_table4.scene import G1Episode, CAMERA_MOUNT
from g1_table4.sonic import JOINT_NAMES, DEFAULT_Q, reorder_joints
from g1_table4.reference import RobotReference, interpolate_reference
from g1_table4.box import measured_box_center
from g1_controller_diagnostics.future import FutureWindowSonicPolicy, sample_window
from g1_controller_diagnostics.planner import SonicPlanner, NATIVE_JOINT_NAMES, build_inputs, valid_frames
from g1_controller_diagnostics.planner_tracking import context_from_actual, resample_native
from g1_box_oracle_development.hand_presets import hand_profile
from .contracts import public_packet, validate_action
from .scenario import SCENARIO_ID, DEEP_SQUAT_REFERENCE_OFFSETS, box_layout
from .posture import RobotSupport
from .walking import (STEP_VERSION, STEP_SPEED_MPS, STEP_WALK_S, STEP_SETTLE_S, STOP_WINDOW_S,
                      compile_forward_step, measured_stable_stop, measured_step_outcome)
from .viewing import VIEW_VERSION, bend_view_program, camera_down_deg
from .hugging import hug_geometry, prepare_hug_program, inward_hug_program, lateral_grip_forces

CODE = Path(__file__).resolve().parents[1]


def project_native_reference(raw, limits):
    """Constrain small neural proposal overshoots; never change weights or decoder outputs."""
    raw, limits = np.asarray(raw), np.asarray(limits)
    if raw.ndim != 2 or limits.shape != (raw.shape[1], 2) or not np.isfinite(raw).all():
        raise ValueError('Finite named native references and original limits are required')
    bounded = np.clip(raw, limits[:, 0] + .002, limits[:, 1] - .002)
    maximum = float(np.max(np.abs(bounded - raw)))
    if maximum > .05:
        raise ValueError('Native reference has a large joint-limit overshoot; no motion executed')
    return bounded, maximum


def arm_reference(robot, targets, rotations=None):
    """Arm-only robot-model IK. The physical scene and its objects are not inputs."""
    m, d = robot.model, robot.data
    saved = d.qpos.copy()
    arm = np.array([i for i, n in enumerate(robot.joint_names)
                    if any(t in n for t in ('shoulder', 'elbow', 'wrist'))])
    columns = robot.vadr[arm]
    low, high = m.jnt_range[robot.jids[arm]].T
    jp = np.zeros((3, m.nv)); jr = np.zeros_like(jp)
    try:
        for _ in range(100):
            mujoco.mj_forward(m, d)
            matrices, errors = [], []
            for side, point in targets.items():
                sid = m.site(side + '_palm_center').id
                mujoco.mj_jacSite(m, d, jp, jr, sid)
                matrices.append(5 * jp[:, columns].copy())
                errors.append(5 * (np.asarray(point) - d.site_xpos[sid]))
                if rotations and side in rotations:
                    current = d.site_xmat[sid].reshape(3, 3)
                    matrices.append(.3 * jr[:, columns].copy())
                    errors.append(.3 * Rotation.from_matrix(rotations[side] @ current.T).as_rotvec())
            for contact, bids, _ in robot._nonhand_contacts():
                if contact.dist >= .002:
                    continue
                j1, j2 = np.zeros_like(jp), np.zeros_like(jp)
                mujoco.mj_jac(m, d, j1, None, contact.pos, bids[0])
                mujoco.mj_jac(m, d, j2, None, contact.pos, bids[1])
                matrices.append((30 * (contact.frame[:3] @ (j2 - j1))[columns])[None])
                errors.append(np.array([30 * (.002 - contact.dist)]))
            a, b = np.vstack(matrices), np.concatenate(errors)
            delta = np.linalg.lstsq(np.vstack([a, np.eye(len(arm)) * .06]),
                                    np.r_[b, np.zeros(len(arm))], rcond=None)[0]
            delta /= max(1., np.max(np.abs(delta)) / .08)
            d.qpos[robot.qadr[arm]] = np.clip(d.qpos[robot.qadr[arm]] + delta, low + .002, high - .002)
            if np.max(np.abs(delta)) < 1e-5:
                break
        mujoco.mj_forward(m, d)
        error = max(float(np.linalg.norm(robot.palm_positions()[s] - targets[s])) for s in targets)
        collision = robot.pose_diagnostics()
        if not collision['collision_free']:
            raise ValueError('Proposed arm pose collides with robot; no motion executed')
        if error > .07:
            raise ValueError(f'Arm goal is out of reach at current body posture (IK error {error:.3f} m)')
        return d.qpos[robot.qadr].copy(), {'palm_error_m': error, **collision}
    finally:
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)


class AuditedEpisode(G1Episode):
    def __init__(self, *args, **kwargs):
        self.native_times, self.native_states = [], []
        self.upper_body_servo = None
        self.upper_servo_trace = []
        self.grip_dwell_s = self.max_grip_dwell_s = self.max_box_bottom_m = 0.
        self.palm_contact_dwell_s = self.palm_grip_dwell_s = self.max_palm_grip_dwell_s = 0.
        self.posture_violation = False
        self.nonfoot_support_dwell_s = 0.
        self.posture_trace = []
        super().__init__(*args, **kwargs)
        self.robot_support = RobotSupport(self.model)
        if self.layout.get('scenario_id') == SCENARIO_ID:
            # Operator recording only. The mounted robot camera remains unchanged.
            cid = self.model.camera('overview').id
            position, look_at = np.array([1.05, -2.6, 1.3]), np.array([1.05, 0., .55])
            z = position - look_at; z /= np.linalg.norm(z)
            x = np.cross([0., 0., 1.], z); x /= np.linalg.norm(x)
            y = np.cross(z, x)
            xyzw = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()
            self.model.cam_pos[cid] = position
            self.model.cam_quat[cid] = xyzw[[3, 0, 1, 2]]
            self.model.cam_fovy[cid] = 44.
            mujoco.mj_forward(self.model, self.data)

    @property
    def done(self):
        return super().done or self.posture_violation

    def policy_tick(self, reference_q, reference_dq=None, root_quat=None, *, sonic_reference_q=None, sonic_reference_dq=None):
        if self.upper_body_servo is not None:
            if hasattr(self.upper_body_servo,'set_base_position'):
                self.upper_body_servo.set_base_position(self.data.qpos[:3])
            self.upper_body_servo.set_reference(reference_q,
                np.zeros(29) if reference_dq is None else reference_dq)
        if getattr(self.upper_body_servo,'full_body_pd',False):
            # This mode replaces every body target, so decoding SONIC here
            # wastes inference and falsely suggests SONIC controls the legs.
            target=np.asarray(reference_q)
            for _ in range(10):
                if self.done:break
                self.physics_tick(target,kp=self._kp,kd=self._kd)
            return target
        return super().policy_tick(reference_q if sonic_reference_q is None else sonic_reference_q,
            reference_dq if sonic_reference_dq is None else sonic_reference_dq,root_quat)

    def physics_tick(self, target_q, **kwargs):
        if self.upper_body_servo is not None:
            if hasattr(self.upper_body_servo,'set_base_position'):
                self.upper_body_servo.set_base_position(self.data.qpos[:3])
            if hasattr(self.upper_body_servo,'set_base_velocity'):
                self.upper_body_servo.set_base_velocity(self.data.qvel[:6])
            if hasattr(self.upper_body_servo,'set_joint_velocity'):
                self.upper_body_servo.set_joint_velocity(self.body_dq)
            if hasattr(self.upper_body_servo,'set_foot_contacts') and (self.upper_body_servo.ticks%5==0 or self.upper_body_servo.solution is None):
                from .wholebody_carry import ground_contact_points
                self.upper_body_servo.set_foot_contacts(ground_contact_points(self))
            if hasattr(self.upper_body_servo,'set_grip_forces'):
                from .palm_lift import hand_contact_report
                report=hand_contact_report(self)
                self.upper_body_servo.set_grip_forces([sum(report['forces_n'][s].values())for s in ('left','right')])
                if hasattr(self.upper_body_servo,'set_hand_wrenches'):
                    self.upper_body_servo.set_hand_wrenches(report['external_palm_wrenches_world'])
            target_q = self.upper_body_servo.motor_targets(target_q, self.body_q,
                self.data.qpos[3:7], self.data.qpos[self.hand_qadr], time_s=float(self.data.time))
            if self.physics_steps % 10 == 0:
                self.upper_servo_trace.append({'time_start_s': float(self.data.time),
                                               **self.upper_body_servo.last})
        super().physics_tick(target_q, **kwargs)
        self.native_times.append(float(self.data.time))
        self.native_states.append(np.r_[self.data.qpos[:7],
            reorder_joints(self.body_q, self.body_joint_names, NATIVE_JOINT_NAMES)])
        posture = self.robot_support.read(self.data)
        self.posture_trace.append({'time_s': float(self.data.time), **posture})
        self.nonfoot_support_dwell_s = (self.nonfoot_support_dwell_s + .002
                                       if posture['nonfoot_floor_normal_n'] > 1. else 0.)
        self.posture_violation |= self.nonfoot_support_dwell_s >= .020 - 1e-9
        # These quantities belong to the verifier, not the actor observation.
        hands, _ = self._contacts()
        extent = abs(self.data.xmat[self._object_id].reshape(3, 3)) @ self.model.geom_size[self._object_geom]
        bottom = float(self.data.qpos[self._oq + 2] - extent[2])
        self.max_box_bottom_m = max(self.max_box_bottom_m, bottom)
        other_support = False
        for contact_index, contact in enumerate(self.data.contact[:self.data.ncon]):
            if self._object_geom not in (contact.geom1, contact.geom2):
                continue
            other = int(contact.geom2 if contact.geom1 == self._object_geom else contact.geom1)
            if not any(other in geoms for geoms in self._hand_geoms.values()):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, contact_index, force)
                other_support |= force[0] > .1
        valid = len(hands) == 2 and bottom > .08 and not other_support and not self._fall and not self._invalid
        self.grip_dwell_s = self.grip_dwell_s + .002 if valid else 0.
        self.max_grip_dwell_s = max(self.max_grip_dwell_s, self.grip_dwell_s)
        from .palm_lift import hand_contact_report
        palm = hand_contact_report(self)['palm_support_verified']
        self.palm_contact_dwell_s = self.palm_contact_dwell_s+.002 if palm else 0.
        self.palm_grip_dwell_s = self.palm_grip_dwell_s+.002 if valid and palm else 0.
        self.max_palm_grip_dwell_s = max(self.max_palm_grip_dwell_s,self.palm_grip_dwell_s)


class PhysicalSession:
    def __init__(self, output, *, layout=None, render=True, record_video=True, physics_limit_s=90., policy=None, planner=None):
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.ep = AuditedEpisode(box_layout() if layout is None else layout, render=render,
                                 limit_s=physics_limit_s, stop_on_success=True)
        self.nominal_box_size_xyz = tuple(self.ep.layout.get('box_nominal_size_xyz_m', (.16,.16,.16)))
        self.policy = policy or FutureWindowSonicPolicy(CODE / 'assets/sonic_table4')
        self.ep.connect_sonic(self.policy)
        self.planner, self.robot = planner, RobotReference()
        self.last_q = reorder_joints(DEFAULT_Q, JOINT_NAMES, self.ep.body_joint_names)
        self.root_ref = np.array([1., 0., 0., 0.])
        self.command_trace, self.actions = [], []
        self.palm_grasp_active = False
        self.deep_palm_seat=True
        self.palm_preshape_profile='legacy_side'
        self.upright_carry_ready=False
        self.loaded_walk_cycles=0;self.loaded_forward_m=0.
        self.motion_counter = 0
        self.frame_count, self.phase = 0, 'initial'
        self.video = None
        if render and record_video:
            self.video = subprocess.Popen([
                'ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                '-video_size', '1280x480', '-framerate', '10', '-i', '-', '-an',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(self.output / 'physics.mp4')], stdin=subprocess.PIPE)

    def milestones(self):
        complete=bool(self.ep._success and not self.ep.posture_violation)
        return {'bilateral_contact_observed': bool(self.ep._both_contact),
                'lift_8cm_observed': bool(self.ep._lifted),
                'grasp_held_2s_verified': self.ep.max_grip_dwell_s >= 2.,
                'task_complete_verified': complete,
                'requested_full_sequence_verified':bool(complete and getattr(self,'upright_carry_ready',False)and
                    getattr(self,'loaded_walk_cycles',0)>0 and getattr(self,'loaded_forward_m',0.)>=.8),
                'current_two_second_grasp_verified':bool(self.ep.grip_dwell_s>=2.),
                'current_full_palm_two_second_grasp_verified':bool(getattr(self.ep,'palm_grip_dwell_s',0.)>=2.),
                'upright_carry_observed':bool(getattr(self,'upright_carry_ready',False)),
                'loaded_walking_cycles_verified':int(getattr(self,'loaded_walk_cycles',0)),
                'loaded_walking_forward_m':float(getattr(self,'loaded_forward_m',0.)),
                'fall': bool(self.ep._fall), 'invalid_physics': bool(self.ep._invalid),
                'posture_violation': bool(self.ep.posture_violation),
                'full_palm_contact_current': bool(getattr(self.ep,'palm_contact_dwell_s',0.)>0),
                'full_palm_grasp_held_2s_verified': bool(getattr(self.ep,'max_palm_grip_dwell_s',0.)>=2.)}

    def _record_frame(self):
        if self.video is None:
            return
        panel = np.concatenate([self.ep.render('overview'), self.ep.render('g1_rgbd')], axis=1)
        self.video.stdin.write(panel.tobytes())
        self.frame_count += 1

    def _path(self, q, dq=None, quat=None, hand_end=None, *, sonic_reference_q=None,com_targets=None,root_targets=None):
        q = np.asarray(q, dtype=float)
        if q.ndim != 2 or q.shape[1] != 29 or not np.isfinite(q).all():
            raise ValueError('Expected a finite body-reference path')
        limits = self.ep.model.jnt_range[self.ep._body_ids]
        if np.any(q < limits[:, 0] - 1e-6) or np.any(q > limits[:, 1] + 1e-6):
            raise ValueError('Reference exceeds original joint limits; no motion executed')
        dq = np.vstack([np.diff(q, axis=0), np.zeros((1, 29))]) * 50 if dq is None else np.asarray(dq)
        quat = np.tile(self.root_ref, (len(q), 1)) if quat is None else np.asarray(quat)
        if com_targets is not None:
            com_targets=np.asarray(com_targets,dtype=float)
            if com_targets.shape!=(len(q),2)or not np.isfinite(com_targets).all():raise ValueError('Expected a finite robot COM target path')
        if root_targets is not None:
            root_targets=np.asarray(root_targets,dtype=float)
            if root_targets.shape!=(len(q),7)or not np.isfinite(root_targets).all():raise ValueError('Expected robot base tracking targets')
        native=None if sonic_reference_q is None else np.asarray(sonic_reference_q,dtype=float)
        if native is not None and (native.shape!=q.shape or not np.isfinite(native).all()or
            np.any(native<limits[:,0]-1e-6)or np.any(native>limits[:,1]+1e-6)):
            raise ValueError('Native gait encoder references must match the bounded body29 path')
        native_dq=None if native is None else np.vstack([np.diff(native,axis=0),np.zeros((1,29))])*50
        qs = np.stack([reorder_joints(row, self.ep.body_joint_names, JOINT_NAMES) for row in (q if native is None else native)])
        dqs = np.stack([reorder_joints(row, self.ep.body_joint_names, JOINT_NAMES) for row in (dq if native is None else native_dq)])
        hand_start = self.ep.hand_targets.copy()
        index = self.motion_counter
        self.motion_counter += 1
        np.savez_compressed(self.output / f'proposed_action_{index:03d}.npz',
                            q=q, dq=dq, root_quat_wxyz=quat,desired_root_pose_targets=np.array([])if root_targets is None else root_targets)
        for i in range(len(q)):
            if self.ep.done:
                break
            self.policy.set_window(*sample_window(qs, dqs, quat, i))
            if hand_end is not None:
                self.ep.hand_targets = hand_start + (i + 1) / len(q) * (hand_end - hand_start)
            before = float(self.ep.data.time)
            if com_targets is not None:self.ep.upper_body_servo.set_com_target(com_targets[i])
            if root_targets is not None:self.ep.upper_body_servo.set_root_target(root_targets[i])
            if native is None:self.ep.policy_tick(q[i], reference_dq=dq[i], root_quat=quat[i])
            else:self.ep.policy_tick(q[i],reference_dq=dq[i],root_quat=quat[i],
                                    sonic_reference_q=native[i],sonic_reference_dq=native_dq[i])
            self.last_q, self.root_ref = q[i].copy(), quat[i].copy()
            self.command_trace.append({'time_start_s': before, 'time_end_s': float(self.ep.data.time),
                'body_reference29': q[i].tolist(), 'body_joint_names': list(self.ep.body_joint_names),
                'hand_reference14': self.ep.hand_targets.tolist(), 'root_reference_wxyz': quat[i].tolist(),
                'phase': self.phase})
            if native is not None:self.command_trace[-1]['sonic_reference29']=native[i].tolist()
            if len(self.command_trace) % 5 == 0:
                self._record_frame()
            if len(self.command_trace)%50==0:
                from .palm_lift import hand_contact_report
                (self.output/'controller_live.json').write_text(json.dumps({
                    'physics_s':float(self.ep.data.time),'phase':self.phase,
                    'ground_support':self.ep.robot_support.read(self.ep.data),
                    'hand_contact':hand_contact_report(self.ep),'verification':self.milestones()})+'\n')

    def _remember_visible_target(self,observation):
        target=observation.get('target_measurement',{})
        if target.get('visible') and target.get('source')=='current_rgb_depth':
            self.last_visible_target_measurement={'time_s':float(observation['time_s']),
                                                   'measurement':deepcopy(target)}

    def observation(self):
        observation = self.ep.observe()
        self._remember_visible_target(observation)
        prop = observation['proprioception']
        prop['hand_joint_names'] = list(self.ep.hand_joint_names)
        prop['hand_q'] = self.ep.data.qpos[self.ep.hand_qadr].tolist()
        measured = reorder_joints(prop['joint_q'], prop['joint_names'], self.robot.joint_names)
        orientation = np.asarray(prop['root_quat_wxyz'])
        self.robot.set_measured(np.r_[np.zeros(3), orientation], measured)
        torso = self.robot.model.body('torso_link').id
        camera_local = self.robot.data.xpos[torso] + self.robot.data.xmat[torso].reshape(3, 3) @ CAMERA_MOUNT
        root = np.r_[np.asarray(observation['camera']['position']) - camera_local, orientation]
        self.robot.set_measured(root, measured)
        for name, value in zip(prop['hand_joint_names'], prop['hand_q']):
            self.robot.data.qpos[self.robot.model.jnt_qposadr[self.robot.model.joint(name).id]] = value
        mujoco.mj_forward(self.robot.model, self.robot.data)
        observation['robot_fk'] = {'palms_xyz': {s: p.tolist() for s, p in self.robot.palm_positions().items()},
                                  'root_height_m': float(root[2]),
                                  'ground_support': self.ep.robot_support.read(self.ep.data),
                                  'hand_lateral_contact_forces_n': lateral_grip_forces(self.ep.model,
                                      self.ep.data,self.ep._object_geom,self.ep._hand_geoms),
                                  'hug_geometry': hug_geometry(self.ep.model, self.ep.data)}
        from .palm_lift import hand_contact_report
        observation['robot_fk']['hand_contact_quality']=hand_contact_report(self.ep)
        observation['robot_fk']['robot_com_xyz']=self.robot.data.subtree_com[self.robot.model.body('pelvis').id].tolist()
        observation['last_issued'] = {'body_joint_targets': dict(zip(self.ep.body_joint_names, self.last_q.tolist())),
                                    'hand_targets': self.ep.hand_targets.tolist()}
        observation['task_prior'] = {'nominal_box_size_xyz_m': list(self.nominal_box_size_xyz),
                                     'box_sliding_friction': self.ep.layout['friction']}
        if getattr(self,'palm_grasp_active',False)and observation['target_measurement'].get('visible'):
            from .rgbd_box import measure_visible_box
            try:observation['target_measurement']['oriented_extent']=measure_visible_box(observation,self.nominal_box_size_xyz)
            except ValueError as exc:observation['target_measurement']['extent_unavailable']=str(exc)
        return observation['rgb'], public_packet(observation)

    def _arm_move(self, targets, seconds, rotations=None):
        if getattr(self,'palm_grasp_active',False):
            from .palm_lift import bounded_palm_move
            if rotations is None:
                rotations={s:self.ep.data.site_xmat[self.ep.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in targets}
            return bounded_palm_move(self,targets,seconds,rotations)
        self.observation()
        actual = self.robot.data.qpos[self.robot.qadr].copy()
        desired, diagnostic = arm_reference(self.robot, targets, rotations)
        measured = reorder_joints(actual, self.robot.joint_names, self.ep.body_joint_names)
        desired = reorder_joints(desired, self.robot.joint_names, self.ep.body_joint_names)
        target = self.last_q.copy()
        for i, name in enumerate(self.ep.body_joint_names):
            if any(part in name for part in ('shoulder', 'elbow', 'wrist')):
                target[i] += desired[i] - measured[i]
        path = interpolate_reference(self.last_q, target, seconds, max_speed=.8)
        self._path(path)
        return diagnostic

    def execute(self, name, params):
        p = validate_action(name, params)
        before = self.ep.physics_steps
        self.phase = name
        info = {}
        if name == 'observe':
            pass
        elif name == 'prepare_box_hug':
            info = prepare_hug_program(self)
        elif name == 'hug_box':
            info = inward_hug_program(self)
        elif name == 'tighten_box_grip':
            from .grip import tighten_grip_program
            info = tighten_grip_program(self, step_m=p.get('step_m', .005), steps=p.get('steps', 2))
        elif name == 'upright_carry':
            from .carry import upright_carry_program
            info=upright_carry_program(self)
        elif name == 'place_box_on_table':
            from .placement import place_box_on_table
            info=place_box_on_table(self)
        elif name in ('hold', 'set_hands'):
            seconds = p.get('seconds', 1.)
            hand = None
            if name == 'set_hands':
                if getattr(self,'palm_grasp_active',False) and p.get('finger_curl',0.)>.08:
                    raise ValueError('Full-palm mode requires finger_curl <= 0.08; release by separating the palms')
                if getattr(self,'palm_grasp_active',False) and p.get('thumb_fold',0.)!=0.:
                    raise ValueError('Full-palm mode preserves thumb clearance; omit thumb_fold or use zero')
                ids = [self.ep.model.joint(n).id for n in self.ep.hand_joint_names]
                if getattr(self,'palm_grasp_active',False):
                    from .palm_lift import palm_hand_targets
                    if self.palm_preshape_profile=='low_side_palm':
                        from .palm_lift import low_side_hand_targets
                        hand=low_side_hand_targets(self.ep.hand_joint_names,self.ep.model.jnt_range[ids],curl=p.get('finger_curl',0.))
                    else:hand=palm_hand_targets(self.ep.hand_joint_names,self.ep.model.jnt_range[ids],curl=p.get('finger_curl',0.))
                else:
                    hand = hand_profile(self.ep.hand_joint_names, self.ep.model.jnt_range[ids],
                                        thumb_fold=p.get('thumb_fold', 0.), finger_curl=p.get('finger_curl', 0.))
            else:
                trace_start = len(self.ep.posture_trace)
                hold_start_s = float(self.ep.data.time)
            self._path(np.tile(self.last_q, (max(1, round(seconds * 50)), 1)), hand_end=hand)
            if name == 'hold':
                info = measured_stable_stop(self.ep.posture_trace[trace_start:])
                elapsed_s = float(self.ep.data.time) - hold_start_s
                info['stable_stop_verified'] = info['stable_stop_verified'] and elapsed_s >= STOP_WINDOW_S - 1e-8
        elif name == 'joint_move':
            target = self.last_q.copy()
            for key, value in p['joints'].items():
                if key not in self.ep.body_joint_names:
                    raise ValueError('Only named body joints may be commanded')
                target[self.ep.body_joint_names.index(key)] = value
            self._path(interpolate_reference(self.last_q, target, p.get('seconds', 2.), max_speed=.8))
        elif name == 'bend_to_view_box':
            support = self.ep.robot_support.read(self.ep.data)
            if len(self.ep.native_times) < 51 or not support['both_feet_loaded'] or self.ep.done:
                raise ValueError('Need a stable supported robot and actual history before bending to view')
            identifier = f'bend_to_view_box_{self.motion_counter:03d}'
            self.motion_counter += 1
            before_rgb, before_packet = self.observation()
            cv2.imwrite(str(self.output / f'{identifier}_before_robot.jpg'),
                        cv2.cvtColor(before_rgb, cv2.COLOR_RGB2BGR))
            first_command = len(self.command_trace)
            rgb, packet, quality, subactions = bend_view_program(self, before_packet)
            self.phase = name
            cv2.imwrite(str(self.output / f'{identifier}_after_robot.jpg'),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            commands = self.command_trace[first_command:]
            if commands:
                np.savez_compressed(self.output / f'{identifier}.npz',
                    reference_time_s=np.array([c['time_start_s']-commands[0]['time_start_s'] for c in commands]),
                    reference_q29=np.array([c['body_reference29'] for c in commands]),
                    hand_targets14=np.array([c['hand_reference14'] for c in commands]),
                    reference_root_quat_wxyz=np.array([c['root_reference_wxyz'] for c in commands]),
                    body_joint_names=np.array(self.ep.body_joint_names),
                    hand_joint_names=np.array(self.ep.hand_joint_names),
                    version=VIEW_VERSION, reference_root_xyz_applied=False)
            tail = [r for r in self.ep.posture_trace if r['time_s'] > self.ep.data.time - .5 - 1e-8]
            stable = bool(len(tail) >= 249 and all(r['both_feet_loaded'] and r['heels_and_toes_down'] and
                                                 r['nonfoot_floor_normal_n'] <= 1. for r in tail))
            physical_ok = not any(self.milestones()[k] for k in ('fall', 'invalid_physics', 'posture_violation'))
            info = {**quality, 'primitive_version': VIEW_VERSION,
                    'view_verified': bool(quality['view_usable'] and stable and physical_ok),
                    'actual_root_drop_m': before_packet['robot_fk']['root_height_m']-packet['robot_fk']['root_height_m'],
                    'camera_down_deg_before': camera_down_deg(before_packet),
                    'camera_down_deg_after': camera_down_deg(packet),
                    'stable_support_verified': stable, 'target_measurement': packet['target_measurement'],
                    'issued_reference_id': identifier if commands else None,
                    'robot_camera_mount_modified': False, 'reference_root_xyz_applied': False,
                    'subactions': subactions}
            (self.output / f'{identifier}_view.json').write_text(json.dumps(info, indent=2) + '\n')
        elif name == 'forward_step' and getattr(getattr(self.ep,'upper_body_servo',None),'full_body_pd',False):
            if not getattr(self,'upright_carry_ready',False):
                raise ValueError('Loaded walking requires a verified upright_carry transition')
            from .supported_gait import supported_carry_step,table_approach_advance
            support=self.ep.robot_support.read(self.ep.data)
            feet_x=float(np.mean([f['sole_xyz_m'][0]for f in support['feet'].values()]))
            if feet_x>1.705:raise ValueError('Already too close to the table for another loaded step')
            if feet_x>=1.665:
                info={'placement_stance_ready':True,'already_at_placement_stance':True,
                      'step_verified':False,'stable_stop_verified':bool(support['both_feet_loaded']and support['heels_and_toes_down']),
                      'actual_forward_m':0.}
            else:
                info=supported_carry_step(self,advance_m=table_approach_advance(feet_x))
                current=self.ep.robot_support.read(self.ep.data)
                current_x=np.mean([f['sole_xyz_m'][0]for f in current['feet'].values()])
                info['placement_stance_ready']=bool(info['step_verified']and 1.665<=current_x<=1.705)
        elif name == 'forward_step':
            support = self.ep.robot_support.read(self.ep.data)
            if len(self.ep.native_times) < 51 or support['root_height_m'] < .65 or not support['both_feet_loaded']:
                raise ValueError('Reach a stable standing posture with both feet loaded before forward_step')
            self.planner = self.planner or SonicPlanner(CODE / 'assets/sonic_native_planner/planner_sonic.onnx')
            context, times = context_from_actual(self.ep.native_times, self.ep.native_states)
            heading = float(Rotation.from_quat(self.ep.data.qpos[[4, 5, 6, 3]]).as_euler('xyz')[2])
            frames = compile_forward_step(self.planner, context, heading)
            refs = resample_native(frames, hold_s=STEP_SETTLE_S)
            q = np.stack([reorder_joints(row, JOINT_NAMES, self.ep.body_joint_names) for row in refs['joint_q_sonic']])
            q, projection = project_native_reference(q, self.ep.model.jnt_range[self.ep._body_ids])
            native_gait_q=q.copy()if getattr(self.ep.upper_body_servo,'loaded_sonic_carry',False)else None
            arm = [i for i, n in enumerate(self.ep.body_joint_names)
                   if any(part in n for part in ('shoulder', 'elbow', 'wrist'))]
            q[:, arm] = self.last_q[arm]
            dq = np.vstack([np.diff(q, axis=0), np.zeros((1, 29))]) * 50
            identifier = f'forward_step_{self.motion_counter:03d}'
            np.savez_compressed(self.output / f'{identifier}.npz',
                                raw_native_frames=frames, reference_q29=q, reference_dq29=dq,
                                reference_time_s=refs['time_s'],
                                reference_root_quat_wxyz=refs['root_quat_wxyz'],
                                body_joint_names=np.array(self.ep.body_joint_names),
                                hand_targets14=self.ep.hand_targets.copy(),
                                hand_joint_names=np.array(self.ep.hand_joint_names),
                                actual_initial_context=context, context_time_s=times,
                                speed_command_mps=STEP_SPEED_MPS, planned_walk_s=STEP_WALK_S,
                                heading_rad=heading, version=STEP_VERSION,
                                reference_root_xyz_applied=False)
            start = len(self.ep.posture_trace)
            measured_start = {'time_s': float(self.ep.data.time), **support}
            self._path(q, dq, refs['root_quat_wxyz'],sonic_reference_q=native_gait_q)
            info = {**measured_step_outcome([measured_start, *self.ep.posture_trace[start:]],
                                           heading, self.milestones()),
                    'primitive_version': STEP_VERSION, 'issued_reference_id': identifier,
                    'reference_root_xyz_applied': False, 'arm_and_finger_references_preserved': True,
                    'neural_reference_limit_projection_max_rad': projection}
        elif name == 'body_motion' and (getattr(self,'palm_grasp_active',False)or getattr(self,'calibrated_box_control',False)) and p['mode']==0:
            from .palm_lift import stand_preserving_grasp
            info=stand_preserving_grasp(self,hold_s=p.get('hold_s',2.))
        elif name == 'body_motion':
            if len(self.ep.native_times) < 51:
                raise ValueError('Need actual standing history before native planning')
            self.planner = self.planner or SonicPlanner(CODE / 'assets/sonic_native_planner/planner_sonic.onnx')
            context, times = context_from_actual(self.ep.native_times, self.ep.native_states)
            inputs = build_inputs(context, mode=p['mode'], height=p.get('height', .5), seed=0)
            raw = dict(zip((o['name'] for o in self.planner.outputs), self.planner.session.run(None, inputs)))
            frames = valid_frames(raw['mujoco_qpos'], raw['num_pred_frames'])
            refine_squat = (self.ep.layout.get('scenario_id') == SCENARIO_ID and
                            p['mode'] == 4 and p.get('height', .5) <= .42)
            refs = resample_native(frames, hold_s=0. if refine_squat else p.get('hold_s', 1.))
            q = np.stack([reorder_joints(row, JOINT_NAMES, self.ep.body_joint_names) for row in refs['joint_q_sonic']])
            dq = np.stack([reorder_joints(row, JOINT_NAMES, self.ep.body_joint_names) for row in refs['joint_dq_sonic']])
            if p.get('preserve_arms', False):
                arm = [i for i, n in enumerate(self.ep.body_joint_names) if any(s in n for s in ('shoulder', 'elbow', 'wrist'))]
                q[:, arm] = self.last_q[arm]; dq[:, arm] = 0.
            raw_q = q.copy()
            q, projection = project_native_reference(q, self.ep.model.jnt_range[self.ep._body_ids])
            if projection > 0:
                dq = np.vstack([np.diff(q, axis=0), np.zeros((1, 29))]) * 50
            np.savez_compressed(self.output / f'native_planner_{self.motion_counter:03d}.npz',
                                raw_reference=raw_q, bounded_reference=q, actual_past_context=context,
                                context_time_s=times, raw_native_frames=frames)
            self._path(q, dq, refs['root_quat_wxyz'])
            info = {'native_valid_frames': len(frames), 'reference_root_xyz_applied': False,
                    'neural_reference_limit_projection_max_rad': projection}
            if refine_squat and not self.ep.done:
                target = self.last_q.copy()
                limits = self.ep.model.jnt_range[self.ep._body_ids]
                for side in ('left', 'right'):
                    for joint, offset in DEEP_SQUAT_REFERENCE_OFFSETS.items():
                        index = self.ep.body_joint_names.index(f'{side}_{joint}_joint')
                        target[index] = np.clip(target[index] + offset,
                                                limits[index, 0] + .002, limits[index, 1] - .002)
                self._path(interpolate_reference(self.last_q, target, 3., max_speed=.8))
                if p.get('hold_s', 1.) > 0 and not self.ep.done:
                    self._path(np.tile(self.last_q, (max(1, round(p.get('hold_s', 1.) * 50)), 1)))
                info['robot_only_squat_refinement'] = {
                    'reference_offsets_rad': DEEP_SQUAT_REFERENCE_OFFSETS,
                    'transition_s': 3., 'bounded_by_original_joint_limits': True,
                    'object_state_used': False, 'weights_and_motor_limits_changed': False}
        elif name == 'reach_box':
            _, obs = self.observation()
            center = measured_box_center(obs['target_measurement'], nominal_size_xyz=self.nominal_box_size_xyz) + p.get('offset_xyz_m', [0., 0., 0.])
            gap = p.get('gap_m', .24)
            targets = {side: center + [0., sign * gap / 2, 0.]
                       for side, sign in [('left', 1), ('right', -1)]}
            rotations = None
            if 'palm_roll_rad' in p:
                rotations = {side: Rotation.from_rotvec([sign * p['palm_roll_rad'], 0., 0.]).as_matrix() @
                    self.robot.data.site_xmat[self.robot.model.site(side + '_palm_center').id].reshape(3, 3)
                    for side, sign in [('left', 1), ('right', -1)]}
            info = self._arm_move(targets, p.get('seconds', 3.), rotations)
        elif name == 'move_palms':
            self.observation()
            targets = {s: point + p.get(s + '_delta', p.get('delta', [0., 0., 0.]))
                       for s, point in self.robot.palm_positions().items()}
            info = self._arm_move(targets, p.get('seconds', 2.))
        elif name not in ('finish',):
            raise ValueError('Skill execution belongs to the experiment runner')
        if name=='forward_step'and info.get('step_verified')and getattr(self,'palm_grasp_active',False):
            self.loaded_walk_cycles=getattr(self,'loaded_walk_cycles',0)+1
            self.loaded_forward_m=getattr(self,'loaded_forward_m',0.)+max(0.,info['actual_forward_m'])
        result = {'physics_steps_executed': self.ep.physics_steps - before,
                  'physics_time_s': float(self.ep.data.time), 'episode_done': bool(self.ep.done),
                  'verification': self.milestones(), **info}
        self.actions.append({'name': name, 'parameters': p, 'result': result})
        return result

    def close(self):
        if self.video is not None:
            self.video.stdin.close()
            code = self.video.wait(timeout=30)
            self.video = None
            if code:
                raise RuntimeError('Physics video encoder failed')
        (self.output / 'issued_commands.json').write_text(json.dumps(self.command_trace) + '\n')
        if self.ep.upper_servo_trace:
            (self.output / 'upper_servo_50hz.json').write_text(json.dumps(self.ep.upper_servo_trace) + '\n')
        (self.output / 'robot_posture_500hz.json').write_text(json.dumps(self.ep.posture_trace) + '\n')
        np.savez_compressed(self.output / 'actual_robot_500hz.npz',
                            time_s=np.asarray(self.ep.native_times),
                            root7_joint29_native=np.asarray(self.ep.native_states).reshape(-1, 36),
                            native_joint_names=np.array(NATIVE_JOINT_NAMES))
        (self.output / 'physics_evaluator_only.json').write_text(json.dumps({
            **self.ep.result(), 'max_box_bottom_m': self.ep.max_box_bottom_m,
            'posture_violation': bool(self.ep.posture_violation),
            'max_verified_grip_dwell_s': self.ep.max_grip_dwell_s,
            'max_full_palm_grip_dwell_s':self.ep.max_palm_grip_dwell_s}) + '\n')
        self.ep.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
