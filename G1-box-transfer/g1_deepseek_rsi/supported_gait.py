"""Slow physical carrying gait through measured support and robot-model IK.

This gait is a separate gravity/PD controller, not a SONIC leg output. SONIC
continues to serve the unloaded approach. No actual base or object state is set.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .palm_lift import smooth_reference,hand_contact_report
from .quasistatic_lift import activate,support_load

VERSION='wholebody_full_palm_carry_gait_v3'


def table_approach_advance(foot_x):
    """Leave a full measured footfall for the final table approach cycle."""
    remaining=1.685-float(foot_x)
    if remaining<.06-1e-9:raise ValueError('Too near the table for another full carrying footfall')
    return float(remaining if remaining<=.12 else min(.12,max(.06,remaining-.065)))


def swing_positions(start,advance_m,count=13,*,landing=None,end_clearance_m=0.):
    phase=np.linspace(0.,1.,count)
    points=np.tile(np.asarray(start,dtype=float),(count,1))
    finish=np.asarray(start)+[advance_m,0.,0.]if landing is None else np.asarray(landing,dtype=float)
    finish[2]=end_clearance_m
    points=(1-phase[:,None])*np.asarray(start)+phase[:,None]*finish
    points[:,2]+=.04*np.sin(np.pi*phase)
    points[0]=start;points[-1]=finish
    return points


def _phase(session, *, com_end, feet_path=None, seconds=5.,height=.70,label='weight shift'):
    from g1_table4.sonic import reorder_joints
    from .run import save
    _,packet=session.observation();robot=session.robot
    start_feet=robot.foot_positions()
    rotations={}
    for side in start_feet:
        current=robot.data.site_xmat[robot.model.site(side+'_sole').id].reshape(3,3)
        rotations[side]=Rotation.from_euler('z',Rotation.from_matrix(current).as_euler('xyz')[2]).as_matrix()
    start_com=robot.data.subtree_com[robot.model.body('pelvis').id,:2].copy()
    goal=session.carry_pose_goal
    palm_rotations={s:r.copy()for s,r in goal.rotations.items()}
    extent=packet['target_measurement'].get('oriented_extent')
    if extent and getattr(session,'palm_preshape_profile','legacy_side')!='low_side_palm':
        box=np.asarray(extent['rotation_world_from_box']);down=-box[:,2];normal=box[:,1]
        desired=np.column_stack([down,normal,np.cross(down,normal)])
        for side in palm_rotations:
            current=robot.data.site_xmat[robot.model.site(side+'_palm_center').id].reshape(3,3)
            change=Rotation.from_matrix(desired@current.T).as_rotvec()
            change*=min(1.,.15/max(np.linalg.norm(change),1e-8))
            palm_rotations[side]=Rotation.from_rotvec(change).as_matrix()@current
        goal.rotations={s:r.copy()for s,r in palm_rotations.items()}
    h=float(robot.data.qpos[2]);waist=goal.waist_pitch
    commands=[session.last_q.copy()];quats=[session.root_ref.copy()];diagnostics=[]
    roots=[robot.data.qpos[:7].copy()]
    measured=reorder_joints(robot.data.qpos[robot.qadr].copy(),robot.joint_names,session.ep.body_joint_names)
    bias=np.clip(session.last_q-measured,-.10,.10)
    if getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False):bias[:]=0.
    count=13 if feet_path is None else len(next(iter(feet_path.values())))
    for index,f in enumerate(np.linspace(0.,1.,count)[1:],1):
        robot.feet={s:p.copy()if feet_path is None else feet_path[s][index].copy()for s,p in start_feet.items()}
        robot.foot_rotations=rotations;robot.com_xy=(1-f)*start_com+f*np.asarray(com_end)
        palms=goal.targets(robot.com_xy)
        result=robot.solve(palms=palms,palm_rotations=palm_rotations,pelvis_height=(1-f)*h+f*height,
            waist_pitch=waist,waist_weight=20.,com_weight=40.,iterations=220,avoid_self_collisions=True)
        info={k:result[k]for k in ['position_error_m','foot_error_m','com_error_m','collision_free','maximum_self_penetration_m']}
        diagnostics.append(info)
        if not result['feasible']or info['com_error_m']>.012:
            save(session.output/'supported_gait_rejected_plan.json',{'phase':label,'diagnostics':diagnostics,
                'self_contacts':result['self_contacts'],'planned_qpos':robot.data.qpos.tolist()})
            raise ValueError('Supported carrying phase is unreachable: '+str(info))
        target=reorder_joints(result['joint_q'],robot.joint_names,session.ep.body_joint_names)+bias
        limits=session.ep.model.jnt_range[session.ep._body_ids]
        commands.append(np.clip(target,limits[:,0]+.002,limits[:,1]-.002))
        quats.append(result['planned_root_pose'][3:7])
        roots.append(result['planned_root_pose'].copy())
    reference=smooth_reference(np.array(commands),np.array(quats),duration_s=seconds,max_speed=.35,max_acceleration=.5)
    session.phase='supported carry | '+label
    t=reference['time_s']/reference['duration_s'];u=10*t**3-15*t**4+6*t**5
    com_targets=(1-u[:,None])*start_com+u[:,None]*np.asarray(com_end)
    from .wholebody_carry import root_pose_path
    root_targets=root_pose_path(roots,reference)if getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False)else None
    session._path(reference['q'],reference['dq'],reference['quat'],com_targets=com_targets,root_targets=root_targets)
    if session.ep.done:raise ValueError('Physical episode stopped during supported carry')
    return {'phase':label,'duration_s':reference['duration_s'],'diagnostics':diagnostics}


def _confirm_swing_touchdown(session, servo, stance, swing, landing, flat):
    from .foot_placement import settle_swing_foot

    use_measured_contacts = getattr(servo, 'inverse_dynamics_carry', False)
    if use_measured_contacts:
        servo.touchdown_foot = swing
    try:
        for attempt in range(2):
            if attempt:
                servo.set_support((stance,), {stance: 1.})
            touchdown = settle_swing_foot(session, swing, landing, flat)
            servo.set_support(('left', 'right'), 'com_projection')
            session.execute('hold', {'seconds': .6})
            if session.ep.done:
                raise ValueError('Physical episode stopped during touchdown confirmation')
            if not use_measured_contacts:
                return touchdown
            support = session.ep.robot_support.read(session.ep.data)
            if support['both_feet_loaded'] and support['heels_and_toes_down']:
                return {**touchdown, 'double_support_confirmation_retries': attempt}
        raise ValueError('Swing foot did not establish stable double support before the next weight shift')
    finally:
        if use_measured_contacts:
            servo.touchdown_foot = None


def _supported_carry_step(session, *, advance_m=.12):
    from .run import save
    from .walking import measured_step_outcome
    if not .06<=advance_m<=.20:raise ValueError('Use a short bounded carrying step')
    support=session.ep.robot_support.read(session.ep.data)
    if not support['both_feet_loaded']or not support['heels_and_toes_down']or getattr(session,'carry_failed',False):
        raise ValueError('Carrying requires a stable double-foot start without an earlier failed cycle')
    if session.ep.grip_dwell_s<2. or not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('Supported carrying requires a current held box and palm contact')
    goal=session.ep.upper_body_servo.grip_goal
    activate(session,grip_force_goal=goal)
    servo=session.ep.upper_body_servo;servo.enable_carry_damping(root_reference=session.root_ref)
    if not hasattr(session,'carry_pose_goal'):
        from .placement import ensure_transport_clearance
        from .carry_pose import CarryPoseGoal
        clearance=ensure_transport_clearance(session)
        save(session.output/'transport_clearance.json',clearance)
        from .wholebody_carry import activate_wholebody_carry
        activate_wholebody_carry(session)
        servo=session.ep.upper_body_servo
        session.observation();robot=session.robot
        palms=robot.palm_positions()
        rotations={s:robot.data.site_xmat[robot.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in palms}
        com=robot.data.subtree_com[robot.model.body('pelvis').id,:2].copy()
        waist=session.last_q[session.ep.body_joint_names.index('waist_pitch_joint')]
        session.carry_pose_goal=CarryPoseGoal.capture(palms,rotations,com,waist)
        save(session.output/'carry_pose_goal.json',session.carry_pose_goal.to_dict())
    _,start_packet=session.observation()
    start_extent=start_packet['target_measurement'].get('oriented_extent')
    if not start_extent:raise ValueError('Need a current visible held-box extent before carrying')
    box_start=np.asarray(start_extent['center_xyz_m'])
    phases=[];start=len(session.ep.posture_trace);started_at=float(session.ep.data.time)
    support=session.ep.robot_support.read(session.ep.data)
    initial={'time_s':float(session.ep.data.time),**support}
    session.observation();cycle_feet=session.robot.foot_positions()
    for stance,swing in [('left','right'),('right','left')]:
        session.observation();feet=session.robot.foot_positions()
        inward=feet[swing][:2]-feet[stance][:2];inward/=-max(np.linalg.norm(inward),1e-8)
        # Leave an inner margin for finite tracking/CoP errors instead of
        # steering the measured COM toward the sole's outer edge.
        stance_goal=feet[stance][:2]-.008*inward
        servo.set_support(('left','right'),'com_projection')
        phases.append(_phase(session,com_end=stance_goal,seconds=5.,label='shift over '+stance+' sole'))
        session.execute('hold',{'seconds':.8})
        session.observation()
        # The stance allocation must be physically feasible at the measured
        # configuration before changing to a single supporting foot.
        if not getattr(servo,'inverse_dynamics_carry',False):
            support_load(session.robot,sides=(stance,),balance_slack_m=servo.balance_slack_m)
        servo.set_support((stance,),{stance:1.})
        session.phase='supported carry | unload '+swing+' foot'
        session.execute('hold',{'seconds':.6})
        session.observation();feet=session.robot.foot_positions()
        landing=cycle_feet[swing]+[advance_m,0.,0.]
        path={side:(swing_positions(point,advance_m,landing=landing,end_clearance_m=.025)if side==swing else np.tile(point,(13,1)))for side,point in feet.items()}
        phases.append(_phase(session,com_end=stance_goal,feet_path=path,seconds=5.,label='lift advance and land '+swing+' foot'))
        session.observation()
        matrix=session.robot.data.site_xmat[session.robot.model.site(swing+'_sole').id].reshape(3,3)
        flat=Rotation.from_euler('z',Rotation.from_matrix(matrix).as_euler('xyz')[2]).as_matrix()
        phases.append({'phase':'measured flat touchdown '+swing,
                       **_confirm_swing_touchdown(session, servo, stance, swing, landing, flat)})
    session.observation();feet=session.robot.foot_positions();servo.set_support(('left','right'),'com_projection')
    phases.append(_phase(session,com_end=np.mean(list(feet.values()),axis=0)[:2],seconds=4.,label='recenter and settle'))
    session.execute('hold',{'seconds':3.})
    servo.set_support(('left','right'))
    result=measured_step_outcome([initial,*session.ep.posture_trace[start:]],0.,session.milestones(),minimum_forward_m=.65*advance_m)
    _,end_packet=session.observation();end_extent=end_packet['target_measurement'].get('oriented_extent')
    box_forward=None if not end_extent else float(end_extent['center_xyz_m'][0]-box_start[0])
    retained=bool(session.ep.grip_dwell_s>=session.ep.data.time-started_at-.01)
    current_palm=hand_contact_report(session.ep)['palm_support_verified']
    result['step_verified']=bool(result['step_verified']and retained and current_palm and box_forward is not None and box_forward>=.5*advance_m)
    result.update(primitive_version=VERSION,phases=phases,sonic_leg_outputs_used=False,
        original_motor_gains_and_limits=True,root_pose_overridden=False,object_attached=False,
        current_palm_contact=current_palm,continuous_bilateral_unsupported_hold=retained,
        rgbd_box_forward_m=box_forward,commanded_foot_advance_m=advance_m)
    save(session.output/f'supported_carry_step_{session.motion_counter:03d}.json',result)
    return result


def supported_carry_step(session,*,advance_m=.12):
    try:return _supported_carry_step(session,advance_m=advance_m)
    except (ValueError,RuntimeError):
        session.carry_failed=True
        support=session.ep.robot_support.read(session.ep.data)
        if support['both_feet_loaded']:
            session.ep.upper_body_servo.set_support(('left','right'),'com_projection')
        raise
