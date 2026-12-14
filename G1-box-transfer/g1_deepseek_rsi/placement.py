"""Calibrated tabletop placement from current RGB-D and robot-only IK."""
import numpy as np
from scipy.spatial.transform import Rotation

from .palm_lift import smooth_reference,hand_contact_report

VERSION='rgbd_arm_only_weak_palm_seating_and_release_v4'
TABLE_XY=np.array([2.10,0.])
TABLE_HEIGHT=.42


def placement_palm_targets(palms,delta,pair):
    """Translate the measured midpoint while retaining the entry grasp geometry."""
    midpoint=np.mean(list(palms.values()),axis=0)
    return {side:midpoint+sign*.5*np.asarray(pair)+np.asarray(delta[side]if isinstance(delta,dict)else delta)
            for side,sign in [('left',1.),('right',-1.)]}


def placement_delta(packet, *, lower=False,precise=False):
    measured=packet['target_measurement'];extent=measured.get('oriented_extent')
    if not measured.get('visible')or measured.get('source')!='current_rgb_depth'or not extent:
        raise ValueError('Need current RGB-D oriented box geometry for placement')
    center=np.asarray(extent['center_xyz_m']);half=np.asarray(extent['half_extent_world_m'])
    if not np.isfinite(np.r_[center,half,extent['bottom_m']]).all():raise ValueError('Non-finite measured box geometry')
    target=np.array([max(2.075,TABLE_XY[0]-.15+half[0]+.012),0.])
    error=target-center[:2]
    if np.linalg.norm(error)>.35:raise ValueError('Walk closer to the calibrated table before placement')
    bottom=float(extent['bottom_m']);top=float(extent['top_m'])
    if bottom<TABLE_HEIGHT-.012:raise ValueError('Measured held box is below the tabletop; do not release')
    horizontal=error*min(1.,.020/max(np.max(abs(error)),1e-12))if precise else np.clip(error,-.03,.03)
    delta=np.r_[horizontal,0.]
    inside=bool(np.all(abs(center[:2]-TABLE_XY)+half[:2]<np.array([.15,.20])-.002))
    aligned=bool(inside and abs(error[1])<(.004 if precise else .012) and center[0]>=target[0]-(.003 if precise else .008))
    ready=bool(TABLE_HEIGHT-.008<=bottom<=TABLE_HEIGHT+.007)
    if lower:
        if not aligned and not(inside and ready):raise ValueError('Align the measured box over the table before lowering')
        delta[:2]=0.;delta[2]=0. if ready else -float(np.clip(bottom-TABLE_HEIGHT,0.,.008))
    return {'delta_xyz_m':delta.tolist(),'measured_center':center.tolist(),
            'aligned':aligned,'footprint_inside_original_goal':inside,
            'height_ready':ready,
            'measured_top_m':top,'measured_bottom_m':bottom,'table_height_prior_m':TABLE_HEIGHT}


def supported_palm_delta(session,delta,*,seconds=2.,placement_profile=None):
    from g1_table4.sonic import reorder_joints
    session.observation();robot=session.robot
    start_com=robot.data.subtree_com[robot.model.body('pelvis').id,:2].copy()
    servo=session.ep.upper_body_servo
    wbc=bool(getattr(servo,'inverse_dynamics_carry',False))
    # A Cartesian WBC target is the FK of a matched joint/base command.
    # Mixing an old joint goal with a measured base creates a hand jump.
    start_root=servo.root_goal.copy()if wbc else robot.data.qpos[:7].copy()
    measured=reorder_joints(robot.data.qpos[robot.qadr].copy(),robot.joint_names,session.ep.body_joint_names)
    robot.feet=robot.foot_positions()
    robot.foot_rotations={s:robot.data.site_xmat[robot.model.site(s+'_sole').id].reshape(3,3).copy()for s in robot.feet}
    entry=getattr(session,'table_placement_entry',None)
    if placement_profile is not None and entry is not None:
        from .table_placement_ik import solve_placement
        result=solve_placement(robot,entry,delta,placement_profile['drop_m'],
            hold_entry=True,strong=True,refine_center=True,horizontal_span=(.215,.355),
            midpoint_xy=getattr(session,'table_placement_midpoint_xy',None))
    else:
        robot.com_xy=np.mean(list(robot.feet.values()),axis=0)[:2]
        palms={s:p+np.asarray(delta[s]if isinstance(delta,dict)else delta)for s,p in robot.palm_positions().items()}
        rotations={s:robot.data.site_xmat[robot.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in palms}
        waist=float(session.last_q[session.ep.body_joint_names.index('waist_pitch_joint')])
        result=robot.solve(palms=palms,palm_rotations=rotations,pelvis_height=float(robot.data.qpos[2]),
            waist_pitch=waist,waist_weight=20.,com_weight=40.,iterations=240,avoid_self_collisions=True)
    if not result['feasible']:raise ValueError('Supported table approach is unreachable')
    target=reorder_joints(result['joint_q'],robot.joint_names,session.ep.body_joint_names)
    arms=np.array([any(k in n for k in ('shoulder','elbow','wrist'))for n in session.ep.body_joint_names])
    if not wbc:target[arms]+=session.last_q[arms]-measured[arms]
    limits=session.ep.model.jnt_range[session.ep._body_ids]
    bounded=np.clip(target,limits[:,0]+.002,limits[:,1]-.002)
    if max(abs(bounded-target))>.15:raise ValueError('Supported palm correction would wind up at a joint limit')
    reference=smooth_reference(np.stack([session.last_q,bounded]),
        np.stack([session.root_ref,result['planned_root_pose'][3:7]]),duration_s=seconds,max_speed=.3,max_acceleration=.5)
    t=reference['time_s']/reference['duration_s'];u=10*t**3-15*t**4+6*t**5
    com_targets=(1-u[:,None])*start_com+u[:,None]*robot.com_xy
    from .wholebody_carry import root_pose_path
    root_targets=root_pose_path([start_root,result['planned_root_pose']],reference)if wbc else None
    session._path(reference['q'],reference['dq'],reference['quat'],root_targets=root_targets,
        com_targets=com_targets if getattr(session.ep.upper_body_servo,'balance_enabled',False)else None)
    return {k:result[k]for k in('position_error_m','foot_error_m','palm_span_error_m','absolute_target_error_m')if k in result}


def _placing_profile(drop_m,*,forward_reach_m=0.):
    f=float(np.clip((forward_reach_m-.215)/(.350-.215),0.,1.));f=f*f*(3.-2.*f)
    lower=float(np.clip(drop_m/.068,0.,1.))
    return {'adaptive_reach':True,'drop_m':float(drop_m),'com_offset_xy':[.063*f,0.],
        'pelvis_height':float(.750-.100*lower),
        'waist_pitch':float((1.-f)*.015+f*(-.340-.050*lower)),
        'com_weight':115.,'waist_weight':12.,
        'weights':{'foot_translation':110.,'foot_rotation':10.,'palm_translation':260.,
                   'palm_rotation':25.,'pelvis_z':1.5,'pelvis_rotation':4.}}


def recover_table_view(session):
    """Raise and reorient the camera while physically retaining both palm seats."""
    from .table_release import plan_supported_table_view,gravity_waist_torque
    from .wholebody_carry import root_pose_path
    from .run import save
    from g1_table4.sonic import reorder_joints
    count=getattr(session,'placement_view_recoveries',0)
    if count>=2:raise ValueError('Supported table-view recovery budget exhausted')
    support=session.ep.robot_support.read(session.ep.data)
    contact=hand_contact_report(session.ep)
    if (session.ep.done or not contact['palm_support_verified']or
        min(sum(v.values())for v in contact['forces_n'].values())<3. or
        not support['both_feet_loaded']or not support['heels_and_toes_down']or support['nonfoot_floor_normal_n']>1.):
        raise ValueError('Supported camera recovery requires current bilateral palm and foot contact')
    feet_x=np.mean([v['sole_xyz_m'][0]for v in support['feet'].values()])
    if not 1.65<=feet_x<=1.705:
        raise ValueError('Supported camera recovery requires a near-table stance')
    if not getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False):
        raise ValueError('Supported camera recovery requires the current whole-body controller')
    session.observation();nodes=plan_supported_table_view(session.robot)
    session.placement_view_recoveries=count+1
    for index in range(4,len(nodes)):
        node=nodes[index]
        target=reorder_joints(np.asarray(node['joint_q_29']),session.robot.joint_names,session.ep.body_joint_names)
        root=np.asarray(node['root_xyz_wxyz']);start=session.ep.upper_body_servo.root_goal.copy()
        path=smooth_reference(np.stack([session.last_q,target]),np.stack([session.root_ref,root[3:]]),
            duration_s=2. if index==4 else 1.,max_speed=.25,max_acceleration=.5)
        session.phase='table placement | supported camera view recovery'
        session._path(path['q'],path['dq'],path['quat'],root_targets=root_pose_path([start,root],path))
        if session.ep.done or not hand_contact_report(session.ep)['palm_support_verified']:
            raise ValueError('Full-palm contact lost during supported camera recovery')
    session.execute('hold',{'seconds':.5});session.observation()
    support=session.ep.robot_support.read(session.ep.data)
    gravity=gravity_waist_torque(session.robot)
    if (not support['both_feet_loaded']or not support['heels_and_toes_down']or
        support['nonfoot_floor_normal_n']>1. or not hand_contact_report(session.ep)['palm_support_verified']or
        max(abs(gravity[name])for name in ('waist_roll_joint','waist_pitch_joint'))>23.5):
        raise ValueError('Supported camera recovery did not establish a stable release posture')
    save(session.output/f'placement_view_recovery_{count+1:02d}.json',{
        'source':'current_robot_fk_only','nodes':nodes,'gravity_waist_nm':gravity,
        'requires_new_current_rgbd_after_motion':True,'counts_as_rsi_success':False})


def placement_observation(session):
    """Recover cropped geometry through a real viewpoint change, then measure again."""
    rgb,packet=session.observation();target=packet.get('target_measurement',{})
    if target.get('visible')and target.get('source')=='current_rgb_depth'and not target.get('oriented_extent'):
        recover_table_view(session)
        rgb,packet=session.observation();target=packet.get('target_measurement',{})
        if not(target.get('visible')and target.get('source')=='current_rgb_depth'and target.get('oriented_extent')):
            raise ValueError('Need valid current RGB-D box geometry after supported view recovery')
    return rgb,packet


def reseat_table_palm(session,side):
    """Lower the weak palm without changing the body's existing tracking target."""
    from .palm_lift import bounded_palm_move
    session.observation();robot=session.robot;palms=robot.palm_positions()
    rotations={key:robot.data.site_xmat[robot.model.site(key+'_palm_center').id].reshape(3,3).copy()for key in palms}
    targets={key:point+np.array([0.,0.,-.006 if key==side else 0.])for key,point in palms.items()}
    return bounded_palm_move(session,targets,1.5,rotations)


def ensure_table_palm_support(session,*,drop_m=0.,table_support_expected=False):
    """Re-seat a weak side from tactile feedback without moving the other palm."""
    events=[]
    for attempt in range(4):
        if not table_support_expected and session.ep.grip_dwell_s<2.:
            _,packet=placement_observation(session);measured=placement_delta(packet,precise=True)
            table_support_expected=bool(measured['footprint_inside_original_goal']and
                abs(measured['measured_bottom_m']-TABLE_HEIGHT)<=.012)
        report=hand_contact_report(session.ep)
        palm={s:report['forces_n'][s]['palm']for s in('left','right')}
        if report['palm_support_verified']and min(palm.values())>=4.:
            if events:
                session.execute('hold',{'seconds':2.1})
                report=hand_contact_report(session.ep)
                if not table_support_expected and session.ep.grip_dwell_s<2.:
                    _,packet=placement_observation(session);measured=placement_delta(packet,precise=True)
                    table_support_expected=bool(measured['footprint_inside_original_goal']and
                        abs(measured['measured_bottom_m']-TABLE_HEIGHT)<=.012)
                if (not report['palm_support_verified']or (not table_support_expected and session.ep.grip_dwell_s<2.) or
                    min(v['palm']for v in report['forces_n'].values())<3.):continue
            return {'full_palm_restored':True,'adjustments':events}
        support=session.ep.robot_support.read(session.ep.data)
        if (attempt==3 or session.ep.done or (not table_support_expected and session.ep.grip_dwell_s<2.) or
            not support['both_feet_loaded']or not support['heels_and_toes_down']or
            support['nonfoot_floor_normal_n']>1.):
            raise ValueError('Cannot re-seat the weak palm with a stable supported bilateral hold')
        side=min(palm,key=palm.get)
        if min(sum(v.values())for v in report['forces_n'].values())<3.:
            raise ValueError('No force-maintained bilateral contact for a measured palm re-seat')
        session.phase='table placement | tactile '+side+' palm re-seat'
        reseat_table_palm(session,side)
        session.execute('hold',{'seconds':.6})
        _,packet=placement_observation(session)
        if session.ep.grip_dwell_s<2.:
            measured=placement_delta(packet,precise=True)
            table_support_expected=bool(measured['footprint_inside_original_goal']and
                abs(measured['measured_bottom_m']-TABLE_HEIGHT)<=.012)
        palms=session.robot.palm_positions();midpoint=np.mean(list(palms.values()),axis=0)
        session.table_placement_entry.palm_offsets={s:p-midpoint for s,p in palms.items()}
        event={'side':side,'downward_reference_m':.006,'palm_forces_before_n':palm,
               'table_support_expected_from_rgbd':bool(table_support_expected),
               'contact_after':hand_contact_report(session.ep)}
        events.append(event)
        if not hasattr(session,'table_palm_recoveries'):session.table_palm_recoveries=[]
        session.table_palm_recoveries.append(event)
        if getattr(session,'output',None)is not None:
            from .run import save
            save(session.output/'table_palm_recoveries.json',session.table_palm_recoveries)
    raise ValueError('Tactile palm re-seating budget exhausted')


def align_table_box(session,stages,*,drop_m=0.):
    """Re-observe after tactile corrections before accepting horizontal alignment."""
    for index in range(17):
        _,packet=placement_observation(session);before=placement_delta(packet,precise=True)
        supported=bool(before['footprint_inside_original_goal']and
            abs(before['measured_bottom_m']-TABLE_HEIGHT)<=.012)
        if before['footprint_inside_original_goal']and before['height_ready']:
            stages.append(before)
            return before
        feedback=ensure_table_palm_support(session,drop_m=drop_m,table_support_expected=supported)
        _,packet=placement_observation(session);command=placement_delta(packet,precise=True)
        stages.extend([{'palm_support':feedback},command])
        if command['aligned']or(command['footprint_inside_original_goal']and command['height_ready']):
            session.table_placement_midpoint_xy=np.mean(list(session.robot.palm_positions().values()),axis=0)[:2].copy()
            return command
        if index==16:raise ValueError('Measured box did not align over the table')
        session.table_placement_midpoint_xy=None
        session.phase='table placement | measured horizontal box alignment'
        supported_palm_delta(session,command['delta_xyz_m'],seconds=3.,placement_profile=_placing_profile(drop_m))
    raise ValueError('Measured table alignment budget exhausted')


def ensure_transport_clearance(session):
    """Raise the visible box above table height before approaching its front edge."""
    stages=[]
    for index in range(13):
        _,packet=session.observation()
        measured=packet['target_measurement']
        if not measured.get('visible'):raise ValueError('Need a visible held box to set transport clearance')
        extent=measured.get('oriented_extent')
        if not extent:raise ValueError('Need a measured oriented box extent before walking')
        bottom=extent['bottom_m']-extent['conservative_extent_margin_m']
        if bottom>=TABLE_HEIGHT+.055:break
        if index==12:raise ValueError('Cannot establish measured tabletop transport clearance')
        delta=min(.025,TABLE_HEIGHT+.065-bottom)
        session.phase='transport clearance | measured gentle box raise'
        stages.append(supported_palm_delta(session,[0.,0.,delta],seconds=1.2))
    session.execute('hold',{'seconds':3.})
    return {'rgbd_clearance_verified':True,'stages':stages}


def release_recenter_delta(packet):
    """Small current-camera correction for the calibrated tilted-box release."""
    placement_delta(packet, precise=True)
    center=np.asarray(packet['target_measurement']['oriented_extent']['center_xyz_m'])
    # The held box tips flat after disengagement. This calibrated landing offset
    # stays within the original goal; the unchanged verifier checks the landing.
    target=TABLE_XY+np.array([-.005,.017])
    return np.r_[np.clip(target-center[:2],-.03,.03),0.].tolist()


def stabilize_release_posture(session):
    """Keep the palms seated until the robot can support itself after unloading."""
    from .table_release import gravity_waist_torque,plan_supported_release_shape
    from .wholebody_carry import root_pose_path
    from .run import save
    from g1_table4.sonic import reorder_joints
    session.observation()
    before=gravity_waist_torque(session.robot)
    nodes=[]
    if max(abs(before[name])for name in ('waist_roll_joint','waist_pitch_joint'))>23.5:
        if before['waist_roll_joint']<=0.:
            raise ValueError('Release posture is outside the calibrated supported waist branch')
        nodes=plan_supported_release_shape(session.robot)
        save(session.output/'supported_release_shape_reference.json',{
            'source':'current_robot_fk_only','joint_names':session.robot.joint_names,'nodes':nodes,
            'operator_calibrated_control':True,'counts_as_rsi_success':False})
        # Join the previous matching root/joint commands directly to the first
        # useful correction, keeping the measured palms fixed while still loaded.
        for index in range(4,len(nodes)):
            node=nodes[index]
            q=reorder_joints(np.asarray(node['joint_q_29']),session.robot.joint_names,session.ep.body_joint_names)
            root=np.asarray(node['root_xyz_wxyz']);start=session.ep.upper_body_servo.root_goal.copy()
            prior=np.asarray(nodes[index-1]['joint_q_29'])
            interval=max(.6,1.875*max(abs(np.asarray(node['joint_q_29'])-prior))/.4)
            path=smooth_reference(np.stack([session.last_q,q]),np.stack([session.root_ref,root[3:]]),
                duration_s=2. if index==4 else interval,max_speed=.25,max_acceleration=.5)
            session.phase='table placement | self-supporting posture before unloading'
            session._path(path['q'],path['dq'],path['quat'],root_targets=root_pose_path([start,root],path))
            if session.ep.done or not hand_contact_report(session.ep)['palm_support_verified']:
                raise ValueError('Full-palm contact lost while preparing a self-supporting release')
        session.execute('hold',{'seconds':.5})
    session.observation();after=gravity_waist_torque(session.robot)
    support=session.ep.robot_support.read(session.ep.data)
    if max(abs(after[name])for name in ('waist_roll_joint','waist_pitch_joint'))>23.5:
        raise ValueError('Measured unloaded waist demand lacks release effort margin')
    if not support['both_feet_loaded']or not support['heels_and_toes_down']or support['nonfoot_floor_normal_n']>1.:
        raise ValueError('Need bilateral flat-foot support before palm unloading')
    result={'gravity_waist_before_nm':before,'gravity_waist_after_nm':after,'reshape_nodes':len(nodes)}
    save(session.output/'supported_release_posture.json',result)
    return result


def release_supported_box(session):
    """Adjust the held landing position, then withdraw only the arms."""
    from .palm_lift import bounded_palm_move
    from .grip import ramp_palm_pressure
    posture=stabilize_release_posture(session)
    _,packet=placement_observation(session);delta=release_recenter_delta(packet)
    def move(targets,rotations,seconds):
        return bounded_palm_move(session,targets,seconds,rotations)
    def measured_hands():
        session.observation();robot=session.robot
        return robot.palm_positions(),{side:robot.data.site_xmat[robot.model.site(side+'_palm_center').id].reshape(3,3).copy()for side in ('left','right')}
    palms,rotations=measured_hands()
    session.phase='table placement | measured landing-position correction'
    move({side:point+delta for side,point in palms.items()},rotations,3.)
    session.execute('hold',{'seconds':.5})
    if not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('Need current full-palm contact before controlled release')
    from .table_release import gravity_waist_torque
    session.observation();gravity=gravity_waist_torque(session.robot)
    if max(abs(gravity[name])for name in ('waist_roll_joint','waist_pitch_joint'))>23.5:
        raise ValueError('Landing correction left insufficient waist effort margin')
    session.phase='table placement | unload palm pressure'
    ramp_palm_pressure(session,0.)
    palms,rotations=measured_hands()
    axis=palms['left']-palms['right'];axis[2]=0.
    if np.linalg.norm(axis)<.15:raise ValueError('Invalid measured hand gap for release')
    axis/=np.linalg.norm(axis)
    session.phase='table placement | arm-only withdrawal with stable body'
    move({side:palms[side]+sign*.070*axis+[0.,0.,.006]
          for side,sign in [('left',1.),('right',-1.)]},rotations,2.)
    if not session.ep.done:session.execute('hold',{'seconds':4.})
    return {'posture':posture,'measured_landing_delta_xyz_m':delta,'arm_only_separation_per_side_m':.070}


def place_box_on_table(session):
    from .quasistatic_lift import activate
    from .grip import ramp_palm_pressure
    from .run import save
    if not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('Need a currently verified held box before table placement')
    if session.ep.grip_dwell_s<2.:
        _,packet=placement_observation(session);ready=placement_delta(packet,precise=True)
        if not(ready['height_ready']and ready['footprint_inside_original_goal']):
            raise ValueError('Need a currently verified held box or a measured table-supported release pose')
    support=session.ep.robot_support.read(session.ep.data)
    feet_x=np.mean([v['sole_xyz_m'][0]for v in support['feet'].values()])
    if not support['both_feet_loaded']or not support['heels_and_toes_down']or not 1.65<=feet_x<=1.705:
        raise ValueError('Need a stable near-table stance before placement')
    _,packet=placement_observation(session);placement_delta(packet)
    from .table_placement_ik import capture_entry
    session.table_placement_entry=capture_entry(session.robot)
    session.table_placement_midpoint_xy=None
    palms=session.robot.palm_positions()
    session.table_grip_frame={'pair':palms['left']-palms['right'],
        'feet':session.robot.foot_positions(),
        'sole_rotations':{s:session.robot.data.site_xmat[session.robot.model.site(s+'_sole').id].reshape(3,3).copy()for s in palms},
        'rotations':{s:session.robot.data.site_xmat[session.robot.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in palms}}
    save(session.output/'placement_entry_palm_frame.json',{
        'pair':session.table_grip_frame['pair'].tolist(),
        'rotations':{s:r.tolist()for s,r in session.table_grip_frame['rotations'].items()},
        'source':'current_robot_fk','reused_across_alignment_and_lowering':True})
    goal=session.ep.upper_body_servo.grip_goal
    activate(session,grip_force_goal=goal)
    stages=[]
    align_table_box(session,stages)
    _,packet=placement_observation(session)
    session.table_placement_midpoint_xy=np.mean(list(session.robot.palm_positions().values()),axis=0)[:2].copy()
    initial_z=float(np.mean([p[2]for p in packet['robot_fk']['palms_xyz'].values()]))
    for index in range(31):
        _,packet=placement_observation(session);command=placement_delta(packet,precise=True)
        if command['footprint_inside_original_goal']and command['height_ready']:break
        palm_z=float(np.mean([p[2]for p in packet['robot_fk']['palms_xyz'].values()]))
        drop=max(0.,initial_z-palm_z)
        align_table_box(session,stages,drop_m=drop)
        _,packet=placement_observation(session);command=placement_delta(packet,lower=True,precise=True)
        stages.append(command)
        if command['height_ready']:break
        if index==30:raise ValueError('Measured box did not reach table height')
        drop=max(0.,initial_z-float(np.mean([p[2]for p in packet['robot_fk']['palms_xyz'].values()]))-command['delta_xyz_m'][2])
        session.phase='table placement | gentle measured lowering'
        supported_palm_delta(session,command['delta_xyz_m'],seconds=1.5,placement_profile=_placing_profile(drop))
    if session.ep.done or not hand_contact_report(session.ep)['palm_support_verified']:
        raise ValueError('No current full-palm support before measured table release')
    release=release_supported_box(session)
    result={'primitive_version':VERSION,'placement_attempted':True,'stages':stages,'release':release,
        'palm_recovery_events':getattr(session,'table_palm_recoveries',[]),
        'released_and_settled_verified':session.milestones()['task_complete_verified'],
        'object_truth_used_for_commands':False,'object_attached':False,'root_pose_overridden':False}
    save(session.output/'table_placement_receipt.json',result)
    return result
