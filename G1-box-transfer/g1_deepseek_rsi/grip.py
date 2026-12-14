"""Small post-visual-contact preload from robot FK and tactile feedback only."""
import numpy as np
from scipy.spatial.transform import Rotation

from .hugging import hug_geometry, lateral_grip_forces

GRIP_VERSION = 'rgbd_palm_pressure_preload_v2'


def ramp_palm_pressure(session, target_n):
    """Smooth motor-generated squeeze, retaining the seated arm reference."""
    if not np.isfinite(target_n) or not 0.<=target_n<=12.:
        raise ValueError('Palm pressure target must be within 0..12 N')
    servo=session.ep.upper_body_servo;start=servo.grip_goal
    for f in np.linspace(.1,1.,10):
        if session.ep.done:return {'completed':False,'goal_n':servo.grip_goal}
        servo.grip_goal=start+(10*f**3-15*f**4+6*f**5)*(target_n-start)
        session.phase='palm grip | smooth inward force preload'
        session._path(np.tile(session.last_q,(5,1)))
    return {'completed':not session.ep.done,'goal_n':float(servo.grip_goal),
            'physical_arm_reference_preserved':True,'external_force_applied':False}


def inward_targets(palms, step_m):
    if not np.isfinite(step_m) or not .002 <= step_m <= .01:
        raise ValueError('Use .002..01 m inward increments per hand')
    points = {s: np.asarray(palms[s], dtype=float) for s in ('left', 'right')}
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in points.values()):
        raise ValueError('Measured finite palm XYZ positions are required')
    axis = points['left'] - points['right']; axis[2] = 0.
    span = np.linalg.norm(axis)
    if span < .10: raise ValueError('Palm spacing too narrow for another inward increment')
    axis /= span
    return {'left': points['left'] - step_m * axis, 'right': points['right'] + step_m * axis}


def tighten_grip_program(session, *, step_m=.005, steps=2):
    if type(steps) is not int or not 1 <= steps <= 3:
        raise ValueError('Use one to three preload increments')
    if session.ep.upper_body_servo is None or session.ep.done:
        raise ValueError('A prepared hug/contact posture is required before tightening')
    _, packet = session.observation()
    hands, _ = session.ep._contacts()
    if not packet['target_measurement']['visible'] or not hands:
        raise ValueError('Need current RGB-D target and an initial hand contact before preload')
    before = hug_geometry(session.ep.model, session.ep.data)
    entry_rotations = {s: session.ep.data.site_xmat[session.ep.model.site(s+'_palm_center').id].reshape(3, 3).copy()
                       for s in ('left', 'right')}
    def forces():
        return lateral_grip_forces(session.ep.model, session.ep.data,
                                   session.ep._object_geom, session.ep._hand_geoms)
    initial_forces = forces(); stages = []
    for _ in range(steps):
        if session.ep.done: break
        current_forces = forces()
        if max(current_forces.values()) >= 12.: break
        _, current = session.observation()
        palms = current['robot_fk']['palms_xyz']
        if np.linalg.norm(np.asarray(palms['left'])[:2] - np.asarray(palms['right'])[:2]) < session.nominal_box_size_xyz[1] - .04:
            break
        targets = inward_targets(palms, step_m)
        rotations = {s: session.ep.data.site_xmat[session.ep.model.site(s+'_palm_center').id].reshape(3, 3).copy()
                     for s in targets}
        try:
            session.phase = 'visual contact -> bilateral inward preload'
            servo=session.ep.upper_body_servo
            if getattr(session,'palm_grasp_active',False) and hasattr(servo,'grip_goal'):
                # In the compliant force mode, another position offset winds up
                # the IK references and tilts the palms. Map the same requested
                # inward increment to a bounded virtual squeeze stiffness.
                result=ramp_palm_pressure(session,min(12.,servo.grip_goal+550.*step_m))
                session.execute('hold',{'seconds':.5})
            else:
                result = session._arm_move(targets, 1., rotations=rotations)
            stages.append({'ok': True, 'step_per_hand_m': step_m, 'ik': result,
                           'forces_before_n': current_forces, 'forces_after_n': forces()})
        except ValueError as exc:
            stages.append({'ok': False, 'error': str(exc)}); break
        if min(forces().values()) >= 10.: break
    if stages and stages[-1]['ok'] and not session.ep.done:
        session.execute('hold', {'seconds': .4})
    after = hug_geometry(session.ep.model, session.ep.data)
    final_forces = forces(); hands, _ = session.ep._contacts()
    gap_decrease = before['palm_span_m'] - after['palm_span_m']
    pressure_gain = min(final_forces.values()) - min(initial_forces.values())
    completed = (any(s['ok'] for s in stages) and len(hands) == 2 and not session.ep.done
                 and (gap_decrease >= .001 or pressure_gain >= .1))
    return {'primitive_version': GRIP_VERSION, 'preload_completed': bool(completed),
            'palm_gap_before_m': before['palm_span_m'], 'palm_gap_after_m': after['palm_span_m'],
            'actual_palm_gap_decrease_m': gap_decrease,
            'hand_lateral_contact_forces_before_n': initial_forces,
            'hand_lateral_contact_forces_n': final_forces,
            'current_bilateral_contact': len(hands) == 2, 'measured_orientation_used_as_target': True,
            'palm_rotation_change_deg': {s: float(np.degrees(Rotation.from_matrix(
                session.ep.data.site_xmat[session.ep.model.site(s+'_palm_center').id].reshape(3,3) @ entry_rotations[s].T).magnitude()))
                for s in entry_rotations},
            'step_per_hand_m': step_m, 'stages': stages, 'box_lift_or_placement_claimed': False}
