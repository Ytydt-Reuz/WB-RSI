"""Track calibrated robot references from a checked, current physical state."""
from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from g1_table4.box import measured_box_center
from g1_table4.sonic import reorder_joints

from . import grip, palm_lift, quasistatic_lift, smooth_squat, wholebody_carry
from .scenario import NOMINAL_BOX_SIZE_XYZ_M


VERSION = 'calibrated_low_palm_box_tools_v1'
PREFIX_TICKS = 95
SIDES = ('left', 'right')
FOOT_ALIGNMENT_TOLERANCE_M = .025
NOMINAL_FLOOR_CENTER_M = (.72, 0., .121)
REACH_TOLERANCE_XYZ_M = (.06, .06, .05)
OPEN_ARM_JOINTS = {'left_shoulder_roll_joint': .55, 'right_shoulder_roll_joint': -.55,
                   'left_shoulder_pitch_joint': -.2, 'right_shoulder_pitch_joint': -.2,
                   'left_elbow_joint': .2, 'right_elbow_joint': .2}


@dataclass
class MotionReference:
    q: np.ndarray
    root: np.ndarray
    seconds: np.ndarray
    feet: np.ndarray


def _raw_reference(reference, name):
    if reference is None:
        try:
            from . import calibrated_box_reference
            reference = getattr(calibrated_box_reference, name)
        except (ImportError, AttributeError) as exc:
            raise ValueError('The calibrated box primitive has no installed reference') from exc
    if not isinstance(reference, Mapping):
        raise ValueError('The calibrated primitive requires a reference object')
    return reference


def _motion_reference(session, raw):
    ep = session.ep
    try:
        names = raw['joint_names']
        if len(names) != 29 or set(names) != set(ep.body_joint_names):
            raise ValueError('Reference must use exactly the original 29 body joint names')
        order = [names.index(name) for name in ep.body_joint_names]
        nodes = raw['nodes']
        q = np.asarray([node['joint_q_29'] for node in nodes], dtype=float)[:, order]
        root = np.asarray([node['root_xyz_wxyz'] for node in nodes], dtype=float)
        seconds = np.asarray([node['interval_to_this_node_s'] for node in nodes], dtype=float)
        feet = np.asarray([raw['foot_world_anchors'][side]['xyz'] for side in SIDES], dtype=float)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError('Incomplete calibrated robot reference') from exc
    if (len(q) < 2 or root.shape != (len(q), 7) or seconds.shape != (len(q),) or feet.shape != (2, 3)
            or not all(np.isfinite(values).all() for values in (q, root, seconds, feet))
            or np.any(seconds[1:] <= 0.) or not np.allclose(np.linalg.norm(root[:, 3:], axis=1), 1., atol=1e-5)):
        raise ValueError('Invalid calibrated robot reference geometry or timing')
    limits = ep.model.jnt_range[ep._body_ids]
    if np.any(q[1:] < limits[:, 0] - 1e-6) or np.any(q[1:] > limits[:, 1] + 1e-6):
        raise ValueError('Calibrated motion exceeds original joint limits')
    return MotionReference(q, root, seconds, feet)


def _receipt(**feedback):
    return {'primitive_version': VERSION, 'primitive_origin': 'operator_calibrated_robot_control',
            'counts_as_prior_rsi_success': False, 'object_truth_used_for_commands': False,
            'root_pose_overridden': False, **feedback}


def _check_size(session):
    size = np.asarray(session.nominal_box_size_xyz, dtype=float)
    if size.shape != (3,) or not np.allclose(size, NOMINAL_BOX_SIZE_XYZ_M, rtol=0., atol=1e-9):
        raise ValueError('Calibrated floor grasp requires the nominal 0.16 x 0.32 x 0.24 m box')


def _stable_feet(support):
    return (support['both_feet_loaded'] and support['heels_and_toes_down']
            and support['nonfoot_floor_normal_n'] <= 1.)


def _measured_feet(support):
    feet = np.asarray([support['feet'][side]['sole_xyz_m'] for side in SIDES], dtype=float)
    if feet.shape != (2, 3) or not np.isfinite(feet).all():
        raise ValueError('Need finite measured anchors for both soles')
    return feet


def _foot_frame(support, reference):
    feet = _measured_feet(support)
    translation = feet.mean(axis=0) - reference.feet.mean(axis=0)
    if np.any(np.linalg.norm(feet - (reference.feet + translation), axis=1) > FOOT_ALIGNMENT_TOLERANCE_M):
        raise ValueError('Individual sole anchors do not match the calibrated stance')
    return feet, translation


def _floor_target(session, packet):
    target = packet.get('target_measurement', {})
    if target.get('visible'):
        return target, False
    cached = getattr(session, 'last_visible_target_measurement', None)
    if cached:
        time_s = cached.get('time_s')
        if isinstance(time_s, (int, float)) and np.isfinite(time_s) and 0. <= time_s <= packet['time_s'] + 1e-8:
            return cached.get('measurement', {}), True
    raise ValueError('Approach needs a current or previously visible robot RGB-D box measurement')


def _check_reach(session, target, feet, reference):
    center = measured_box_center(target, nominal_size_xyz=session.nominal_box_size_xyz)
    expected = np.asarray(NOMINAL_FLOOR_CENTER_M) - reference.feet.mean(axis=0)
    if np.any(abs(center - feet.mean(axis=0) - expected) > REACH_TOLERANCE_XYZ_M):
        raise ValueError('Current RGB-D box position is outside the calibrated floor-grasp reach')


def _check_limb_contact(session):
    ep = session.ep
    if ep.done:
        raise ValueError('Physical episode stopped during the calibrated motion')
    hand_geoms = set().union(*ep._hand_geoms.values())
    for index, contact in enumerate(ep.data.contact[:ep.data.ncon]):
        if ep._object_geom not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == ep._object_geom else contact.geom1
        if other in hand_geoms or int(ep.model.geom_bodyid[other]) not in ep.robot_support.robot_bodies:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(ep.model, ep.data, index, wrench)
        if wrench[0] > .1:
            raise ValueError('A non-hand robot link is contacting the box')


def _hand_profile(session, raw):
    names = session.ep.hand_joint_names
    ids = [session.ep.model.joint(name).id for name in names]
    target = palm_lift.low_side_hand_targets(names, session.ep.model.jnt_range[ids])
    stated = raw.get('hand_profile', {})
    if any(name not in stated for name in names) or not np.allclose([stated[name] for name in names], target):
        raise ValueError('Calibrated floor motion requires the low side-palm hand shape')
    return target


def _play(session, reference, translation, first, last, label):
    servo = session.ep.upper_body_servo
    if not getattr(servo, 'inverse_dynamics_carry', False):
        raise ValueError('Calibrated tracking requires the whole-body controller')
    for index in range(first, last + 1):
        target = reference.q[index]
        root = reference.root[index].copy()
        root[:3] += translation
        start = servo.root_goal.copy()
        seconds = max(.4, reference.seconds[index], 1.875 * abs(root[2] - start[2]) / .04)
        path = palm_lift.smooth_reference(np.stack([session.last_q, target]),
            np.stack([session.root_ref, root[3:]]), duration_s=seconds, max_speed=.3, max_acceleration=.5)
        session.phase = f'calibrated box | {label} {index}/{last}'
        session._path(path['q'], path['dq'], path['quat'], root_targets=wholebody_carry.root_pose_path([start, root], path))
        _check_limb_contact(session)


def prepare_program(session, reference=None):
    """Open the arms and track the calibrated supported floor descent."""
    _check_size(session)
    raw = _raw_reference(reference, 'FLOOR_REFERENCE')
    motion = _motion_reference(session, raw)
    if raw.get('open_node') != 25 or raw.get('closed_node') != 40 or len(motion.q) <= 40:
        raise ValueError('The calibrated floor reference must contain the open and closed poses')
    hand_target = _hand_profile(session, raw)
    ep = session.ep
    support = ep.robot_support.read(ep.data)
    if (ep.done or len(ep.native_times) < 51 or support['root_height_m'] <= .65 or not _stable_feet(support)
            or getattr(session, 'palm_grasp_active', False) or getattr(session, '_calibrated_floor_preparation', None)):
        raise ValueError('Calibrated preparation requires an unused, stable standing approach with both soles loaded')
    feet, _ = _foot_frame(support, motion)
    _, packet = session.observation()
    measured, cached = _floor_target(session, packet)
    _check_reach(session, measured, feet, motion)
    _check_limb_contact(session)

    session.last_q = ep.body_q.copy()
    quasistatic_lift.activate(session, grip_force_goal=0.)
    session.execute('joint_move', {'joints': OPEN_ARM_JOINTS.copy(), 'seconds': 2.})
    session.execute('hold', {'seconds': 1.})
    session.observation()
    command = reorder_joints(session.last_q, ep.body_joint_names, session.robot.joint_names)
    prefix = smooth_squat.plan_squat(session.robot, command=command)
    if len(prefix['q']) <= PREFIX_TICKS:
        raise ValueError('Standing reference cannot supply the calibrated entry prefix')
    order = [session.robot.joint_names.index(name) for name in ep.body_joint_names]
    session.phase = 'calibrated box | supported open-arm entry'
    session._path(prefix['q'][:PREFIX_TICKS, order], prefix['dq'][:PREFIX_TICKS, order], prefix['quat'][:PREFIX_TICKS])
    _check_limb_contact(session)
    support = ep.robot_support.read(ep.data)
    if not _stable_feet(support):
        raise ValueError('Both measured soles must remain supported at the calibrated entry')
    _, translation = _foot_frame(support, motion)
    session.phase = 'calibrated box | low side-palm hand shape'
    session._path(np.tile(session.last_q, (150, 1)), hand_end=hand_target)
    _check_limb_contact(session)
    wholebody_carry.activate_wholebody_carry(session, preparation=True)
    _check_limb_contact(session)
    session.palm_preshape_profile = 'low_side_palm'
    _play(session, motion, translation, 1, raw['open_node'], 'supported descent')
    session.execute('hold', {'seconds': 2.})
    _check_limb_contact(session)
    _, packet = session.observation()
    geometry = packet['robot_fk']['hug_geometry']
    support = packet['robot_fk']['ground_support']
    verified = bool(_stable_feet(support)
                    and abs(support['root_height_m'] - motion.root[25, 2] - translation[2]) <= .07)
    if verified:
        session._calibrated_floor_preparation = (motion, translation, _measured_feet(support))
    return _receipt(prep_verified=verified, preparation_verified=verified, hug_geometry=geometry,
                    stable_support_verified=verified, prefix_ticks=PREFIX_TICKS,
                    used_last_visible_rgbd=cached)


def _full_palms(session):
    contact = palm_lift.hand_contact_report(session.ep)
    verified = bool(contact['palm_support_verified'] and all(
        sum(contact['forces_n'][side].values()) >= 3. for side in SIDES))
    return contact, verified


def hug_program(session, reference=None):
    """Close the calibrated side approach and verify a force-maintained palm seat."""
    _check_size(session)
    prepared = getattr(session, '_calibrated_floor_preparation', None)
    if prepared is None or getattr(session, 'palm_grasp_active', False):
        raise ValueError('A verified calibrated open-arm preparation is required before hugging')
    motion, translation, open_feet = prepared
    if reference is not None:
        supplied = _motion_reference(session, _raw_reference(reference, 'FLOOR_REFERENCE'))
        if any(not np.array_equal(a, b) for a, b in ((motion.q, supplied.q), (motion.root, supplied.root),
                                                    (motion.seconds, supplied.seconds), (motion.feet, supplied.feet))):
            raise ValueError('The hug reference must match the prepared motion')
    support = session.ep.robot_support.read(session.ep.data)
    feet = _measured_feet(support)
    if (not _stable_feet(support) or np.any(np.linalg.norm(feet - open_feet, axis=1) > FOOT_ALIGNMENT_TOLERANCE_M)
            or abs(support['root_height_m'] - motion.root[25, 2] - translation[2]) > .07):
        raise ValueError('The robot has moved away from the calibrated open-arm pose')
    _check_limb_contact(session)
    _play(session, motion, translation, 26, 40, 'side-palm closure')
    grip.ramp_palm_pressure(session, 4.5)
    session.execute('hold', {'seconds': 2.})
    _check_limb_contact(session)
    contact, ready = _full_palms(session)
    session.palm_grasp_active = True
    session._calibrated_hug_ready = ready
    return _receipt(loaded_grasp_ready=ready, full_hand_contact_verified=bool(contact['palm_support_verified']),
                    bilateral_hug_contact_verified=ready, hand_contact=contact)


def lift_program(session, reference=None):
    """Lift from seated and preloaded palms without requiring an earlier airborne hold."""
    _check_size(session)
    ep = session.ep
    support = ep.robot_support.read(ep.data)
    servo = ep.upper_body_servo
    _, verified = _full_palms(session)
    if (ep.done or not getattr(session, '_calibrated_hug_ready', False) or not _stable_feet(support)
            or not getattr(servo, 'inverse_dynamics_carry', False) or not verified or servo.grip_goal < 9.):
        raise ValueError('Calibrated lift requires a current bilateral palm grasp, preload, and two supported soles')
    motion = _motion_reference(session, _raw_reference(reference, 'LIFT_REFERENCE'))
    _, translation = _foot_frame(support, motion)
    if (abs(support['root_height_m'] - motion.root[0, 2] - translation[2]) > .07
            or np.max(abs(ep.body_q - motion.q[0])) > .3):
        raise ValueError('Current robot preload pose is outside the calibrated lift entry')
    _check_limb_contact(session)
    quasistatic_lift.configure_loaded_contacts(session)
    _check_limb_contact(session)
    wholebody_carry.activate_wholebody_carry(session, preparation=False)
    _check_limb_contact(session)
    _, verified = _full_palms(session)
    if not verified:
        raise ValueError('Current full-palm preload was lost before lifting')
    _play(session, motion, translation, 1, len(motion.q) - 1, 'supported loaded rise')
    session.execute('hold', {'seconds': 3.})
    _check_limb_contact(session)
    contact, verified = _full_palms(session)
    actual_height = ep.robot_support.read(ep.data)['root_height_m']
    good = (verified and ep.grip_dwell_s >= 2. and ep.palm_grip_dwell_s >= 2.
            and abs(actual_height - motion.root[-1, 2] - translation[2]) <= .07)
    return _receipt(loaded_lift_verified=bool(good), hand_contact=contact, actual_root_height_m=actual_height)
