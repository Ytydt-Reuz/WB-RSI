"""Feet-supported slow descent, leaving physical root motion to integration."""
import numpy as np
from scipy.spatial.transform import Rotation

from .palm_lift import smooth_reference
from .quasistatic_lift import activate, solve_supported_legs

VERSION='double_foot_smooth_open_arm_squat_v1'


def plan_squat(robot, *, command=None):
    robot.feet=robot.foot_positions()
    robot.foot_rotations={s:robot.data.site_xmat[robot.model.site(s+'_sole').id].reshape(3,3).copy()for s in robot.feet}
    start_com=robot.data.subtree_com[robot.model.body('pelvis').id,:2].copy()
    end_com=np.mean(list(robot.feet.values()),axis=0)[:2]
    height=float(robot.data.qpos[2]);waist=float(robot.data.qpos[robot.model.joint('waist_pitch_joint').qposadr[0]])
    initial=Rotation.from_quat(robot.data.qpos[[4,5,6,3]])
    euler=initial.as_euler('xyz');end=Rotation.from_euler('xyz',[0.,.08,euler[2]])
    change=(end*initial.inv()).as_rotvec()
    commands=[robot.data.qpos[robot.qadr].copy()if command is None else np.asarray(command).copy()]
    quats=[robot.data.qpos[3:7].copy()];diagnostics=[]
    for f in np.linspace(0.,1.,31)[1:]:
        quat=(Rotation.from_rotvec(f*change)*initial).as_quat()[[3,0,1,2]]
        result=solve_supported_legs(robot,height=(1-f)*height+f*.41,
            waist_pitch=(1-f)*waist+f*.45,com_xy=(1-f)*start_com+f*end_com,orientation=quat)
        info={k:result[k]for k in ['foot_error_m','height_error_m','com_error_m','collision_free','maximum_self_penetration_m']}
        if info['foot_error_m']>.005 or info['com_error_m']>.015 or not info['collision_free']:
            raise ValueError('Slow squat pose is infeasible: '+str(info))
        commands.append(result['joint_q']);quats.append(result['planned_root_pose'][3:7]);diagnostics.append(info)
    reference=smooth_reference(np.array(commands),np.array(quats),duration_s=10.,max_speed=.35,max_acceleration=.5)
    reference['diagnostics']=diagnostics
    return reference


def smooth_prepare_program(session):
    from .hugging import preparation_verified
    from .run import save
    from g1_table4.sonic import reorder_joints
    support=session.ep.robot_support.read(session.ep.data)
    if len(session.ep.native_times)<51 or support['root_height_m']<.65 or not support['both_feet_loaded']or session.ep.done:
        raise ValueError('Smooth squat needs stable standing and both loaded feet')
    # The gait's issued waist reference differs from its achieved joint pose.
    # Seed the static controller from measured standing, before opening arms.
    session.last_q=session.ep.body_q.copy()
    activate(session,grip_force_goal=0.)
    session.execute('joint_move',{'joints':{'left_shoulder_roll_joint':.55,'right_shoulder_roll_joint':-.55,
        'left_shoulder_pitch_joint':-.2,'right_shoulder_pitch_joint':-.2,
        'left_elbow_joint':.2,'right_elbow_joint':.2},'seconds':2.})
    session.execute('hold',{'seconds':1.})
    session.observation()
    command=reorder_joints(session.last_q,session.ep.body_joint_names,session.robot.joint_names)
    reference=plan_squat(session.robot,command=command)
    q=np.stack([reorder_joints(row,session.robot.joint_names,session.ep.body_joint_names)for row in reference['q']])
    dq=np.stack([reorder_joints(row,session.robot.joint_names,session.ep.body_joint_names)for row in reference['dq']])
    np.savez_compressed(session.output/'smooth_squat_reference.npz',q=q,dq=dq,quat=reference['quat'])
    save(session.output/'smooth_squat_plan.json',reference['diagnostics'])
    session.phase='smooth descent | fixed soles, open arms and forward waist lean'
    session._path(q,dq,reference['quat'])
    if not session.ep.done:session.execute('hold',{'seconds':3.})
    _,packet=session.observation();geometry=packet['robot_fk']['hug_geometry'];support=packet['robot_fk']['ground_support']
    # A fixed-sole descent retains the verified gait stance (~25cm); the knees
    # still need >=35cm separation and the original full-foot contact checks.
    verified=preparation_verified(geometry,support,minimum_foot_span=.24)and not session.ep.done
    tail=[r for r in session.ep.posture_trace if r['time_s']>session.ep.data.time-.5-1e-8]
    stable=len(tail)>=249 and all(r['both_feet_loaded']and r['heels_and_toes_down']and r['nonfoot_floor_normal_n']<=1. for r in tail)
    verified=verified and stable
    session.smooth_squat_prepared=bool(verified)
    return {'primitive_version':VERSION,'preparation_verified':bool(verified),'hug_geometry':geometry,
            'stable_support_verified':bool(stable),'controller_mode':'double-foot whole-body gravity/PD',
            'new_controller_software_mode':True,
            'reference_duration_s':reference['duration_s'],'controller_software_changed':True,
            'reference_root_xyz_applied':False,'original_motor_gains_and_limits':True}
