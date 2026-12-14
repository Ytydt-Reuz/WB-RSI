"""Coordinated robot-only references for an open-knee, leaning box embrace."""
import numpy as np
import mujoco

HUG_VERSION = 'wb_rsi_full_palm_hug_v5_smooth_squat'


def hug_approach_waypoints(nominal_size_xyz, palm_gap_start, *, palm_height_start=None):
    size=np.asarray(nominal_size_xyz,dtype=float)
    if size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<=0):
        raise ValueError('Expected positive nominal box dimensions')
    end=float(size[1]+.02)
    start=max(float(palm_gap_start),float(size[1]+.16),end)
    high=float(size[2]/2+.12)
    if palm_height_start is not None:high=max(high,float(palm_height_start))
    return list(zip(np.linspace(start,end,5),np.linspace(high,float(size[2]/2+.04),5)))


def lateral_grip_forces(model,data,object_geom,hand_geoms):
    """Tactile side-pressure feedback, without object position/orientation inputs."""
    result={s:0. for s in hand_geoms}
    for i,c in enumerate(data.contact[:data.ncon]):
        if object_geom not in (c.geom1,c.geom2):continue
        other=int(c.geom2 if c.geom1==object_geom else c.geom1)
        side=next((s for s,geoms in hand_geoms.items()if other in geoms),None)
        if side is None:continue
        force=np.zeros(6);mujoco.mj_contactForce(model,data,i,force)
        result[side]+=max(0.,float(force[0]))*abs(float(c.frame[1]))
    return result


def hug_geometry(model, data):
    pelvis = model.body('pelvis').id
    basis = data.xmat[pelvis].reshape(3, 3)
    forward = basis[:, 0].copy(); forward[2] = 0.
    forward /= np.linalg.norm(forward)
    lateral = np.cross([0., 0., 1.], forward)
    knees = {s: data.xpos[model.body(s + '_knee_link').id].copy() for s in ('left', 'right')}
    feet = {s: data.site_xpos[model.site(s + '_sole').id].copy() for s in knees}
    palms = {s: data.site_xpos[model.site(s + '_palm_center').id].copy() for s in knees}
    fingers_down = {s: float(-data.site_xmat[model.site(s + '_palm_center').id].reshape(3, 3)[2, 0])
                    for s in knees}
    up = data.xmat[model.body('torso_link').id].reshape(3, 3)[:, 2]
    waist = model.joint('waist_pitch_joint').id
    return {'knee_span_m': float((knees['left']-knees['right']) @ lateral),
            'foot_span_m': float((feet['left']-feet['right']) @ lateral),
            'palm_span_m': float((palms['left']-palms['right']) @ lateral),
            'torso_forward_lean_deg': float(np.degrees(np.arctan2(up @ forward, up[2]))),
            'waist_pitch_rad': float(data.qpos[model.jnt_qposadr[waist]]),
            'root_height_m': float(data.qpos[2]),
            'finger_down_alignment': fingers_down,
            'palms_xyz': {s: p.tolist() for s, p in palms.items()},
            'knees_xyz': {s: p.tolist() for s, p in knees.items()}}


def coordinated_reference(base, joint_names, initial, *, waist_pitch=.45,
                          hip_yaw_out=.2, hip_roll_extra=.1, ramp_s=2.):
    """Smooth upper-body/hip recipe over a native path; no achieved states here."""
    base, initial = np.asarray(base, dtype=float), np.asarray(initial, dtype=float)
    if base.ndim != 2 or len(base) < 2 or base.shape[1] != 29 or initial.shape != (29,) or ramp_s <= 0:
        raise ValueError('A joint29 reference path and positive ramp are required')
    target = base.copy()
    target[:, joint_names.index('waist_pitch_joint')] = waist_pitch
    for side, sign in (('left', 1), ('right', -1)):
        target[:, joint_names.index(side + '_hip_yaw_joint')] = sign * hip_yaw_out
        target[:, joint_names.index(side + '_hip_roll_joint')] += sign * hip_roll_extra
    for i, name in enumerate(joint_names):
        if any(part in name for part in ('shoulder', 'elbow', 'wrist')):
            target[:, i] = initial[i]
    time = np.arange(len(base)) / 50.
    fraction = np.minimum(time / min(ramp_s, time[-1]), 1.)
    easing = (3*fraction*fraction - 2*fraction*fraction*fraction)[:, None]
    return initial[None, :] + easing*(target-initial[None, :])


def preparation_verified(geometry, support, *, minimum_foot_span=.28):
    return bool(support['both_feet_loaded'] and support['heels_and_toes_down'] and
        support['nonfoot_floor_normal_n'] <= 1. and
        .35 <= geometry['root_height_m'] <= .60 and
        geometry['knee_span_m'] >= .35 and geometry['foot_span_m'] >= minimum_foot_span and
        geometry['palm_span_m'] >= .50 and geometry['waist_pitch_rad'] >= .15 and
        geometry['torso_forward_lean_deg'] >= 25.)


def native_prepare_hug_program(session):
    """Open arms, then coordinate the supported leaning squat; robot inputs only."""
    from pathlib import Path
    from .upper_servo import UpperBodyServo, SERVO_VERSION
    from .control import project_native_reference
    from .scenario import DEEP_SQUAT_REFERENCE_OFFSETS
    from g1_table4.reference import interpolate_reference
    from g1_table4.sonic import JOINT_NAMES, reorder_joints
    from g1_controller_diagnostics.planner import SonicPlanner, build_inputs, valid_frames
    from g1_controller_diagnostics.planner_tracking import context_from_actual, resample_native
    support = session.ep.robot_support.read(session.ep.data)
    if (len(session.ep.native_times) < 51 or support['root_height_m'] < .65 or
        not support['both_feet_loaded'] or session.ep.done):
        raise ValueError('Need a stable standing robot and actual history before hug preparation')
    stages = []

    def record(label):
        stages.append({'phase': label, 'physics_time_s': float(session.ep.data.time),
            'geometry': hug_geometry(session.ep.model, session.ep.data),
            'support': session.ep.robot_support.read(session.ep.data)})

    record('before_opening')
    if session.ep.upper_body_servo is None:
        session.ep.upper_body_servo = UpperBodyServo(session.ep.body_joint_names,
            session.ep.hand_joint_names, include_arms=True, activated_at=float(session.ep.data.time))
        session.ep.controller_name = SERVO_VERSION
    session.execute('joint_move', {'joints': {'left_shoulder_roll_joint': .55,
        'right_shoulder_roll_joint': -.55, 'left_shoulder_pitch_joint': -.2,
        'right_shoulder_pitch_joint': -.2, 'left_elbow_joint': .2, 'right_elbow_joint': .2}, 'seconds': 2.})
    record('arms_open_before_descent')
    session.planner = session.planner or SonicPlanner(Path(__file__).resolve().parents[1] /
                                                      'assets/sonic_native_planner/planner_sonic.onnx')
    if not session.ep.done:
        context, times = context_from_actual(session.ep.native_times, session.ep.native_states)
        inputs = build_inputs(context, mode=4, height=.4, seed=0)
        raw = dict(zip((o['name'] for o in session.planner.outputs), session.planner.session.run(None, inputs)))
        frames = valid_frames(raw['mujoco_qpos'], raw['num_pred_frames'])
        refs = resample_native(frames, hold_s=0.)
        q = np.stack([reorder_joints(row, JOINT_NAMES, session.ep.body_joint_names) for row in refs['joint_q_sonic']])
        q = coordinated_reference(q, session.ep.body_joint_names, session.last_q,
            waist_pitch=.45, hip_yaw_out=.2, hip_roll_extra=.1)
        q, projection = project_native_reference(q, session.ep.model.jnt_range[session.ep._body_ids])
        session.phase = 'open knees + waist lean | native descent'
        session._path(q, quat=refs['root_quat_wxyz'])
        record('leaning_squat')
    if not session.ep.done:
        target = session.last_q.copy(); limits = session.ep.model.jnt_range[session.ep._body_ids]
        for side in ('left', 'right'):
            for joint, offset in DEEP_SQUAT_REFERENCE_OFFSETS.items():
                i = session.ep.body_joint_names.index(side + '_' + joint + '_joint')
                target[i] = np.clip(target[i]+offset, limits[i, 0]+.002, limits[i, 1]-.002)
        session.phase = 'open knees + waist lean | deeper squat'
        session._path(interpolate_reference(session.last_q, target, 3., max_speed=.6))
        if not session.ep.done:
            session.execute('hold', {'seconds': 3.})
        record('open_arm_squat_held')
    geometry = hug_geometry(session.ep.model, session.ep.data)
    support = session.ep.robot_support.read(session.ep.data)
    _, packet = session.observation()
    tail = [r for r in session.ep.posture_trace if r['time_s'] > session.ep.data.time-.5-1e-8]
    stable = len(tail) >= 249 and all(r['both_feet_loaded'] and r['heels_and_toes_down'] and
                                      r['nonfoot_floor_normal_n'] <= 1. for r in tail)
    return {'primitive_version': 'sonic_wide_box_hug_v4_full_palm', 'controller_mode': SERVO_VERSION,
        'new_controller_software_mode': True, 'sonic_weights_and_original_motor_limits_unchanged': True,
        'preparation_verified': bool(preparation_verified(geometry, support) and stable and not session.ep.done),
        'stable_support_verified': bool(stable), 'hug_geometry': geometry, 'stages': stages,
        'target_measurement': packet['target_measurement'], 'reference_root_xyz_applied': False}


def prepare_hug_program(session):
    from .calibrated_box_tools import prepare_program
    session.calibrated_box_control=True
    return prepare_program(session)


def fingertip_approach_program(session):
    """Approach from the sides, close inward, then check physical bilateral contact."""
    from g1_table4.box import measured_box_center
    geometry = hug_geometry(session.ep.model, session.ep.data)
    support = session.ep.robot_support.read(session.ep.data)
    minimum_foot_span=.24 if getattr(session,'smooth_squat_prepared',False)else.28
    if session.ep.upper_body_servo is None or not preparation_verified(geometry, support,minimum_foot_span=minimum_foot_span) or session.ep.done:
        raise ValueError('A verified leaning open-arm preparation is required before inward hug')
    _, packet = session.observation()
    center = measured_box_center(packet['target_measurement'],nominal_size_xyz=session.nominal_box_size_xyz)
    before_gap = geometry['palm_span_m']
    # Dex3's longitudinal +X points down; mirrored finger curls then face inward.
    down_rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    rotations = {s: down_rotation for s in ('left', 'right')}
    stages = []
    # Start high outside the knees, then lower while converging toward the box.
    start_height=max(p[2] for p in geometry['palms_xyz'].values())-center[2]+.02
    for gap, above_center in hug_approach_waypoints(session.nominal_box_size_xyz,before_gap,
                                                  palm_height_start=start_height):
        if session.ep.done:
            break
        targets = {side: center + [0., sign*gap/2, above_center]
                   for side, sign in (('left', 1), ('right', -1))}
        try:
            session.phase = f'hug from sides | gap {gap:.2f} m'
            result = session._arm_move(targets, 2., rotations=rotations)
            stages.append({'gap_m': gap, 'ok': True, 'result': result,
                           'geometry': hug_geometry(session.ep.model, session.ep.data)})
        except ValueError as exc:
            stages.append({'gap_m': gap, 'ok': False, 'error': str(exc)})
            break
    if stages and stages[-1]['ok'] and not session.ep.done:
        session.execute('set_hands', {'finger_curl': .45, 'thumb_fold': .5, 'seconds': 1.})
        for _ in range(3):
            hands, _ = session.ep._contacts()
            if len(hands) == 2 or session.ep.done:
                break
            _, current = session.observation()
            if min(p[2] for p in current['robot_fk']['palms_xyz'].values()) < .21:
                break
            try:
                targets = {s: np.asarray(p)+[0., 0., -.03]
                           for s, p in current['robot_fk']['palms_xyz'].items()}
                session.phase = 'hug inward | lower while keeping fingers down'
                result = session._arm_move(targets, 1.5, rotations=rotations)
                stages.append({'phase': 'lower closed hands by measured 3cm', 'ok': True, 'result': result})
            except ValueError as exc:
                stages.append({'phase': 'lower closed hands', 'ok': False, 'error': str(exc)})
                break
        for _ in range(3):
            if session.ep.done:break
            forces=lateral_grip_forces(session.ep.model,session.ep.data,session.ep._object_geom,
                                       session.ep._hand_geoms)
            if min(forces.values())>=2.5:break
            _,current=session.observation()
            targets={s:np.asarray(p)+[0.,-.01 if s=='left' else .01,0.]
                     for s,p in current['robot_fk']['palms_xyz'].items()}
            current_rotations={s:session.robot.data.site_xmat[
                session.robot.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in targets}
            try:
                session.phase='hug inward | 1cm side preload with original motor limits'
                result=session._arm_move(targets,1.5,rotations=current_rotations)
                stages.append({'phase':'measured 1cm per-hand side preload','ok':True,
                               'result':result,'lateral_force_before_n':forces})
            except ValueError as exc:
                stages.append({'phase':'side preload','ok':False,'error':str(exc)})
                break
        if not session.ep.done:
            session.execute('hold', {'seconds': 2.})
    after = hug_geometry(session.ep.model, session.ep.data)
    hands, _ = session.ep._contacts()
    return {'primitive_version': 'sonic_wide_box_hug_v3', 'hug_geometry': after,
        'palm_gap_before_m': before_gap, 'palm_gap_after_m': after['palm_span_m'],
        'inward_motion_observed': bool(before_gap-after['palm_span_m'] >= .10),
        'current_bilateral_contact': len(hands) == 2,
        'hand_lateral_contact_forces_n':lateral_grip_forces(session.ep.model,session.ep.data,
            session.ep._object_geom,session.ep._hand_geoms),
        'bilateral_hug_contact_verified': bool(len(hands) == 2 and not session.ep.done),
        'stages': stages, 'object_target_source': 'entry current RGB-D; nominal rectangular-size prior',
        'nominal_box_size_xyz_m': list(session.nominal_box_size_xyz),
        'box_lift_or_placement_claimed': False}


def inward_hug_program(session):
    """The historical reach is only a prefix of the complete palm-contact tool."""
    if getattr(session,'calibrated_box_control',False) or getattr(session,'_calibrated_floor_preparation',None) is not None:
        from .calibrated_box_tools import hug_program
        return hug_program(session)
    from .palm_lift import form_palm_grasp
    try:
        return form_palm_grasp(session)
    finally:
        session.palm_grasp_active=True
