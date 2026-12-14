"""Palm-contact sensing and smooth robot-reference generation; no state overrides."""
import numpy as np
import mujoco
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

PALM_LIFT_VERSION = 'whole_palm_side_seated_smooth_lift_v4'


def contact_category(mesh_name):
    if 'hand_palm' in mesh_name: return 'palm'
    if any(x in mesh_name for x in ('hand_index_0', 'hand_middle_0', 'hand_thumb_0')): return 'proximal'
    if 'hand_' in mesh_name: return 'distal'
    return 'wrist'


def hand_contact_report(ep):
    key=(getattr(ep,'physics_steps',None),float(ep.data.time))
    cached=getattr(ep,'_hand_report_cache',None)
    if key[0]is not None and cached is not None and cached[0]==key:return cached[1]
    forces = {s: {k: 0. for k in ('palm', 'proximal', 'distal', 'wrist')} for s in ('left', 'right')}
    details = []
    measured_wrenches={s:np.zeros(6)for s in ('left','right')}
    for index, contact in enumerate(ep.data.contact[:ep.data.ncon]):
        if ep._object_geom not in (contact.geom1, contact.geom2): continue
        other = int(contact.geom2 if contact.geom1 == ep._object_geom else contact.geom1)
        side = next((s for s, geoms in ep._hand_geoms.items() if other in geoms), None)
        if side is None: continue
        mid = int(ep.model.geom_dataid[other])
        name = ep.model.mesh(mid).name if mid >= 0 else ep.model.body(int(ep.model.geom_bodyid[other])).name
        category = contact_category(name or '')
        wrench = np.zeros(6); mujoco.mj_contactForce(ep.model, ep.data, index, wrench)
        frame=np.asarray(contact.frame).reshape(3,3)
        sign=1. if int(contact.geom2)==other else -1.
        force=sign*(frame.T@wrench[:3]);moment=sign*(frame.T@wrench[3:])
        palm=ep.data.site_xpos[ep.model.site(side+'_palm_center').id]
        measured_wrenches[side][:3]+=force
        measured_wrenches[side][3:]+=moment+np.cross(np.asarray(contact.pos)-palm,force)
        # Side support, not a hand resting on the box's top surface.
        lateral = max(0., float(wrench[0])) * abs(float(contact.frame[1]))
        forces[side][category] += lateral
        if wrench[0] > .05:
            details.append({'side': side, 'mesh': name, 'category': category,
                            'normal_force_n': float(wrench[0]), 'lateral_force_n': lateral})
    result={'forces_n': forces, 'contacts': details, 'palm_support_verified': palm_support_verified(forces),
            'external_palm_wrenches_world':{s:v.tolist()for s,v in measured_wrenches.items()}}
    if key[0]is not None:ep._hand_report_cache=(key,result)
    return result


def palm_support_verified(forces):
    return all(forces[s].get('palm', 0.) >= .3 and
               forces[s].get('palm', 0.) + forces[s].get('proximal', 0.) >= .5 * sum(forces[s].values())
               for s in ('left', 'right'))


def side_palm_rotations(palms, rotations):
    """Minimal wrist rotation that seats both palm planes on opposing sides."""
    axis=np.asarray(palms['left'])-np.asarray(palms['right']);axis[2]=0.
    if np.linalg.norm(axis)<.10:raise ValueError('Separated measured hands required')
    axis/=np.linalg.norm(axis);result={}
    for side,matrix in rotations.items():
        normal=matrix[:,1];cross=np.cross(normal,axis);sine=np.linalg.norm(cross)
        if sine<1e-8:
            delta=np.eye(3)if normal@axis>0 else Rotation.from_rotvec(np.pi*matrix[:,0]).as_matrix()
        else:
            delta=Rotation.from_rotvec(cross/sine*np.arctan2(sine,normal@axis)).as_matrix()
        result[side]=delta@matrix
    return result


def smooth_reference(q_knots, quat_knots, *, duration_s=10., max_speed=.4, max_acceleration=.75):
    q, quat = np.asarray(q_knots, dtype=float), np.asarray(quat_knots, dtype=float).copy()
    if q.ndim != 2 or q.shape[1] != 29 or len(q) < 2 or quat.shape != (len(q), 4):
        raise ValueError('Expected robot joint29 and unit quaternion keyframes')
    if not np.isfinite(q).all() or not np.isfinite(quat).all() or min(duration_s, max_speed, max_acceleration) <= 0:
        raise ValueError('Finite references and positive timing limits required')
    if not np.allclose(np.linalg.norm(quat, axis=1), 1., atol=1e-5):
        raise ValueError('Reference orientations must be unit quaternions')
    for i in range(1, len(quat)):
        if quat[i] @ quat[i-1] < 0: quat[i] *= -1
    degree = min(3, len(q)-1)
    interior = np.linspace(0., 1., len(q)-degree+1)[1:-1]
    knots = np.r_[np.zeros(degree+1), interior, np.ones(degree+1)]
    curve = BSpline(knots, q, degree); rotation = BSpline(knots, quat, degree)
    for _ in range(10):
        ticks = max(2, int(np.ceil(duration_s*50)))
        duration_s = ticks / 50.; time = np.arange(ticks+1) / 50.; t = time / duration_s
        u = 10*t**3 - 15*t**4 + 6*t**5
        du = (30*t**2 - 60*t**3 + 30*t**4) / duration_s
        path = curve(u); dq = curve.derivative()(u) * du[:, None]
        quaternions = rotation(u); quaternions /= np.linalg.norm(quaternions, axis=1)[:, None]
        speed = float(np.max(np.abs(np.diff(path, axis=0))) * 50)
        acceleration = float(np.max(np.abs(np.diff(path, n=2, axis=0))) * 2500)
        factor = max(speed / max_speed, np.sqrt(acceleration / max_acceleration))
        if factor <= 1.000001: break
        duration_s *= factor * 1.02
    else: raise ValueError('Unable to produce a bounded slow reference')
    dq[0] = dq[-1] = 0.
    result = {'q': path, 'dq': dq, 'quat': quaternions, 'time_s': time,
            'duration_s': duration_s, 'max_speed_rad_s': speed,
            'max_acceleration_rad_s2': acceleration}
    return result


def palm_hand_targets(names, limits, *, curl=.05):
    limits = np.asarray(limits)
    q = np.zeros(len(names))
    for i, name in enumerate(names):
        mirror = 1. if name.startswith('left') else -1.
        if 'thumb_0' in name: q[i] = 0.
        elif 'thumb_1' in name: q[i] = -mirror * .7
        elif 'thumb_2' in name: q[i] = 0.
        elif 'index' in name or 'middle' in name: q[i] = -mirror * curl
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError('Palm hand shape exceeds original Dex3 limits')
    return q


def low_side_hand_targets(names,limits,*,curl=0.):
    if abs(curl)>.02:raise ValueError('Low side-palm grasp keeps the fingers extended; finger_curl must be <= .02')
    result=np.zeros(len(names))
    for index,name in enumerate(names):
        if 'thumb_0'in name:result[index]=1.
        elif 'thumb_1'in name:result[index]=1. if name.startswith('left')else -1.
    limits=np.asarray(limits)
    if np.any(result<limits[:,0])or np.any(result>limits[:,1]):raise ValueError('Low palm hand profile exceeds original Dex3 limits')
    return result


def bounded_palm_move(session, targets, seconds, rotations):
    """Small measured arm correction with anti-windup at original joint limits."""
    from .control import arm_reference
    from g1_table4.sonic import reorder_joints
    session.observation()
    desired, diagnostic = arm_reference(session.robot, targets, rotations)
    measured = reorder_joints(session.robot.data.qpos[session.robot.qadr], session.robot.joint_names, session.ep.body_joint_names)
    desired = reorder_joints(desired, session.robot.joint_names, session.ep.body_joint_names)
    target = session.last_q.copy()
    arms = np.array([any(k in n for k in ('shoulder','elbow','wrist'))for n in session.ep.body_joint_names])
    target[arms] += desired[arms]-measured[arms]
    limits = session.ep.model.jnt_range[session.ep._body_ids]
    bounded = target.copy()
    bounded[arms] = np.clip(target[arms], limits[arms,0]+.002, limits[arms,1]-.002)
    correction = float(np.max(abs(bounded-target)))
    if correction > .15: raise ValueError('Palm correction would wind up at a joint limit')
    path = smooth_reference(np.stack([session.last_q,bounded]), np.tile(session.root_ref,(2,1)), duration_s=seconds)
    session._path(path['q'],path['dq'],path['quat'])
    return {**diagnostic,'saturation_max_rad':correction}


def form_palm_grasp(session):
    """Flat hand seating while retaining the existing SONIC leg balance."""
    from .hugging import fingertip_approach_program
    seed = fingertip_approach_program(session)
    deep=bool(getattr(session,'deep_palm_seat',False))
    inset=.04 if deep else .015
    stages = []
    if not session.ep.done:
        session.phase = 'palm seating | gradual forward waist lean'
        session.execute('joint_move',{'joints':{'waist_pitch_joint':.515},'seconds':5.})
    ids = [session.ep.model.joint(n).id for n in session.ep.hand_joint_names]
    if not session.ep.done:
        hand = palm_hand_targets(session.ep.hand_joint_names,session.ep.model.jnt_range[ids],curl=0.)
        session.phase = 'palm seating | extended fingers and thumb clearance'
        session._path(np.tile(session.last_q,(150,1)),hand_end=hand)
    if not session.ep.done:
        from .quasistatic_lift import activate,forward_hinge_for_reach
        activate(session,grip_force_goal=0.)
        forward_hinge_for_reach(session,lower_m=.04 if deep else 0.)
    rotations=None
    if not session.ep.done:
        _,packet=session.observation()
        palms={s:np.asarray(v)for s,v in packet['robot_fk']['palms_xyz'].items()}
        initial={s:session.ep.data.site_xmat[session.ep.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in palms}
        rotations=side_palm_rotations(palms,initial)
        for f in np.linspace(.25,1.,4):
            if session.ep.done:break
            _,packet=session.observation()
            points={s:np.asarray(v)for s,v in packet['robot_fk']['palms_xyz'].items()}
            desired={s:Rotation.from_rotvec(f*Rotation.from_matrix(rotations[s]@initial[s].T).as_rotvec()).as_matrix()@initial[s]for s in palms}
            session.phase='palm seating | flatten both palm planes'
            try:
                result=bounded_palm_move(session,points,1.5,desired)
                stages.append({'phase':'palm face alignment','ok':True,**result,'contact':hand_contact_report(session.ep)})
            except ValueError as exc:
                stages.append({'phase':'palm face alignment','ok':False,'error':str(exc)});break
    for step in range(18):
        if session.ep.done: break
        _,packet=session.observation()
        if not packet['target_measurement']['visible']: break
        # Track the current visible top after the light box has moved, not the
        # stale pre-grasp centre. A full hand extends well below this marker.
        top = float(packet['target_measurement']['surface_bounds'][1][2])
        from g1_table4.box import measured_box_center
        center=measured_box_center(packet['target_measurement'],nominal_size_xyz=session.nominal_box_size_xyz)
        height = float(np.clip(top-inset,.19 if deep else .21,.25))
        palms={s:np.asarray(v)for s,v in packet['robot_fk']['palms_xyz'].items()}
        report=hand_contact_report(session.ep)
        if report['palm_support_verified'] and all(p[2]<=height+.01 and abs(p[0]-center[0])<.02 for p in palms.values()):break
        targets={s:p+np.array([np.clip(center[0]-p[0],-.008,.008),0.,np.clip(height-p[2],-.007,.007)])for s,p in palms.items()}
        if max(np.linalg.norm(targets[s]-palms[s])for s in palms)<.001:break
        try:
            session.phase='palm seating | measured 7mm lowering'
            result=bounded_palm_move(session,targets,1.2,rotations)
            stages.append({'phase':'lower complete hand','ok':True,**result,'contact':hand_contact_report(session.ep)})
        except ValueError as exc:
            stages.append({'phase':'lower complete hand','ok':False,'error':str(exc)});break
    for step in range(18):
        contact=hand_contact_report(session.ep)
        if session.ep.done or (contact['palm_support_verified'] and min(sum(f.values())for f in contact['forces_n'].values())>=4.):break
        _,packet=session.observation()
        palms={s:np.asarray(v)for s,v in packet['robot_fk']['palms_xyz'].items()}
        height=float(np.clip(packet['target_measurement']['surface_bounds'][1][2]-inset,.19 if deep else .21,.25))
        forces=hand_contact_report(session.ep)['forces_n']
        targets={s:p+np.array([0.,(-.003 if s=='left'else.003) if sum(forces[s].values())<4. else 0.,
                              -min(.007,max(0.,p[2]-height))])for s,p in palms.items()}
        if max(sum(f.values())for f in forces.values())>12.:break
        try:
            session.phase='palm seating | measured full-hand inward preload'
            result=bounded_palm_move(session,targets,1.2,rotations)
            stages.append({'phase':'palm preload','ok':True,**result,'contact':hand_contact_report(session.ep)})
        except ValueError as exc:
            stages.append({'phase':'palm preload','ok':False,'error':str(exc)});break
    if not session.ep.done:session.execute('hold',{'seconds':1.})
    report=hand_contact_report(session.ep)
    prelift=None
    if not session.ep.done and report['palm_support_verified'] and min(sum(f.values())for f in report['forces_n'].values())>=3.:
        prelift=establish_supported_grip(session)
        report=hand_contact_report(session.ep)
    return {'primitive_version':PALM_LIFT_VERSION,'full_hand_contact_verified':report['palm_support_verified'],
            'deeper_palm_seating':deep,'seating_inset_below_visible_top_m':inset,
            'bilateral_hug_contact_verified':report['palm_support_verified'] and not session.ep.done,
            'loaded_grasp_ready':bool(prelift and prelift['verified'] and report['palm_support_verified']),
            'seed':seed,'hand_contact':report,'stages':stages,
            'supported_grip_handoff':prelift,
            'object_truth_used_for_commands':False,'root_pose_overridden':False,
            'leg_motor_controller':'quasistatic PD/gravity after contact; frozen SONIC for approach',
            'upper_body_controller':'original-gain PD and robot gravity feedforward'}


def establish_supported_grip(session):
    """Establish force-maintained palm contact before a leg-driven initial lift."""
    from .quasistatic_lift import activate
    activate(session,grip_force_goal=4.5)
    report=hand_contact_report(session.ep)
    verified=(not session.ep.done and report['palm_support_verified'] and
              min(sum(f.values())for f in report['forces_n'].values())>=3.)
    return {'verified':bool(verified),'hand_contact':report,
            'box_lift_not_yet_claimed':True,'initial_lift_uses_supported_body_motion':True}


def stand_preserving_grasp(session, *, duration_s=10., hold_s=2.):
    """Gate the supported full-body lift on actual palm contact and pressure."""
    if getattr(session,'calibrated_box_control',False) or getattr(session,'_calibrated_hug_ready',False):
        from .calibrated_box_tools import lift_program
        return lift_program(session)
    support=session.ep.robot_support.read(session.ep.data)
    if support['root_height_m']>.68:
        session.phase='palm stand | hold existing standing reference'
        session._path(np.tile(session.last_q,(max(1,round(max(.5,hold_s)*50)),1)))
        return {'primitive_version':PALM_LIFT_VERSION,'already_upright_hold':True,'root_xyz_applied':False}
    if not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('Need actual bilateral palm support before slow loaded standing')
    if min(sum(f.values())for f in hand_contact_report(session.ep)['forces_n'].values())<3.:
        raise ValueError('Need at least 3N measured inward pressure per hand before loaded standing')
    from .quasistatic_lift import configure_loaded_contacts
    configure_loaded_contacts(session)
    if not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('Palm contact lost while settling before loaded standing')
    return _execute_slow_native_stand(session,duration_s=duration_s,hold_s=hold_s)


def _execute_slow_native_stand(session, *, duration_s, hold_s):
    """Operator-unloaded and actor-guarded loaded calls share this backend."""
    from .quasistatic_lift import execute_supported_lift
    return execute_supported_lift(session,hold_s=hold_s)
