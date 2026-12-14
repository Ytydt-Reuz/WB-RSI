"""Robot-only upright carrying and a continuous handoff to SONIC leg control."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .palm_lift import smooth_reference, hand_contact_report
from .quasistatic_lift import QuasistaticServo, grip_force_gradient, support_load
from .upper_servo import UpperBodyServo

VERSION='sonic_legs_palm_force_carry_v1'
UPRIGHT_VERSION='double_foot_full_palm_upright_v2'


class LegInputAdapter:
    """Explicit hybrid mode: real legs/IMU, nominal upper inputs for leg SONIC.

    The real upper state is retained in physics, logs and every Agent packet;
    the upper actuators use independent gravity/force control. No achieved state
    is changed. This is a controller-input change, not unchanged full-body SONIC.
    """
    def __init__(self,policy):
        from g1_table4.sonic import JOINT_NAMES
        self.policy=policy
        self.upper=np.array([n.startswith('waist_')or any(k in n for k in ('shoulder','elbow','wrist'))for n in JOINT_NAMES])

    def __getattr__(self,name):return getattr(self.policy,name)

    def step(self,q,dq,root,omega,ref,ref_dq,ref_root):
        legs=np.asarray(q).copy();velocity=np.asarray(dq).copy()
        legs[self.upper]=np.asarray(ref)[self.upper];velocity[self.upper]=np.asarray(ref_dq)[self.upper]
        return self.policy.step(legs,velocity,root,omega,ref,ref_dq,ref_root)


def plan_upright(robot, *, command=None,palm_lift_m=.04,com_weight=5.):
    """Tuck the held palms and straighten the torso with both soles fixed."""
    robot.feet=robot.foot_positions()
    robot.foot_rotations={s:robot.data.site_xmat[robot.model.site(s+'_sole').id].reshape(3,3).copy()for s in robot.feet}
    initial=robot.palm_positions()
    rotations={s:robot.data.site_xmat[robot.model.site(s+'_palm_center').id].reshape(3,3).copy()for s in initial}
    start_com=robot.data.subtree_com[robot.model.body('pelvis').id,:2].copy()
    end_com=np.mean(list(robot.feet.values()),axis=0)[:2]
    height=float(robot.data.qpos[2]);waist=float(robot.data.qpos[robot.model.joint('waist_pitch_joint').qposadr[0]])
    commands=[robot.data.qpos[robot.qadr].copy()if command is None else np.asarray(command).copy()]
    quats=[robot.data.qpos[3:7].copy()];diagnostics=[];roots=[robot.data.qpos[:7].copy()]
    for f in np.linspace(0.,1.,25)[1:]:
        robot.com_xy=(1-f)*start_com+f*end_com
        palms={s:p+f*np.array([-.10,0.,palm_lift_m])for s,p in initial.items()}
        result=robot.solve(palms=palms,palm_rotations=rotations,
            pelvis_height=(1-f)*height+f*.77,waist_pitch=(1-f)*waist+f*.03,
            iterations=180,avoid_self_collisions=True,com_weight=com_weight)
        info={k:result[k]for k in ['position_error_m','foot_error_m','collision_free','maximum_self_penetration_m']}
        if not result['feasible']:raise ValueError('Upright carry pose is infeasible: '+str(info))
        diagnostics.append(info);commands.append(result['joint_q']);quats.append(result['planned_root_pose'][3:7]);roots.append(result['planned_root_pose'].copy())
    reference=smooth_reference(np.array(commands),np.array(quats),duration_s=14.,max_speed=.3,max_acceleration=.5)
    reference['diagnostics']=diagnostics
    reference['final_robot_waist_gravity_nm']=float(support_load(robot)['joint_torque'][robot.joint_names.index('waist_pitch_joint')])
    from .wholebody_carry import root_pose_path
    reference['root_pose_targets']=root_pose_path(roots,reference)
    return reference


def upright_carry_program(session):
    from g1_table4.sonic import reorder_joints
    from .run import save
    if not hand_contact_report(session.ep)['palm_support_verified'] or session.ep.grip_dwell_s<2.:
        raise ValueError('A currently supported two-second full-palm grasp is required before tucking')
    _,packet=session.observation()
    geometry=packet['robot_fk']['hug_geometry'];support=packet['robot_fk']['ground_support']
    already=bool(geometry['root_height_m']>.72 and abs(geometry['torso_forward_lean_deg'])<12. and
        support['both_feet_loaded']and support['heels_and_toes_down']and
        max(f['sole_tilt_deg']for f in support['feet'].values())<3. and session.ep.palm_grip_dwell_s>=2.)
    if already:
        session.execute('hold',{'seconds':2.})
        _,current=session.observation();geometry=current['robot_fk']['hug_geometry']
        good=bool(not session.ep.done and session.ep.palm_grip_dwell_s>=2. and geometry['root_height_m']>.72 and
                  abs(geometry['torso_forward_lean_deg'])<12.)
        if not good:raise ValueError('Already-upright held box did not remain verified')
        session.upright_carry_ready=True
        result={'primitive_version':UPRIGHT_VERSION,'upright_carry_verified':True,
            'already_upright_verified':True,'actual_geometry':geometry,'root_pose_overridden':False}
        save(session.output/'upright_carry_receipt.json',result)
        return result
    measured=packet['target_measurement']
    if not measured.get('visible'):raise ValueError('Need visible held box before upright transport posture')
    estimated_bottom=measured['surface_bounds'][1][2]-session.nominal_box_size_xyz[2]
    palm_lift=float(np.clip(.49-estimated_bottom+.02,.04,.18))
    command=reorder_joints(session.last_q,session.ep.body_joint_names,session.robot.joint_names)
    reference=plan_upright(session.robot,command=command,palm_lift_m=palm_lift,com_weight=25.)
    q=np.stack([reorder_joints(row,session.robot.joint_names,session.ep.body_joint_names)for row in reference['q']])
    dq=np.stack([reorder_joints(row,session.robot.joint_names,session.ep.body_joint_names)for row in reference['dq']])
    np.savez_compressed(session.output/'upright_carry_reference.npz',q=q,dq=dq,quat=reference['quat'])
    save(session.output/'upright_carry_plan.json',reference['diagnostics'])
    session.phase='upright carry | tuck box and straighten torso'
    root_targets=reference['root_pose_targets']if getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False)else None
    session._path(q,dq,reference['quat'],root_targets=root_targets)
    if not session.ep.done:session.execute('hold',{'seconds':3.})
    # A transient palm-manifold change at the end of unbending may reset the
    # strict current-palm dwell. Allow measured settling before certifying it.
    if not session.ep.done and session.ep.palm_grip_dwell_s<2. and hand_contact_report(session.ep)['palm_support_verified']:
        session.execute('hold',{'seconds':3.})
    _,packet=session.observation();geometry=packet['robot_fk']['hug_geometry']
    good=bool(not session.ep.done and abs(geometry['torso_forward_lean_deg'])<12. and
              geometry['root_height_m']>.72 and hand_contact_report(session.ep)['palm_support_verified']and
              session.ep.palm_grip_dwell_s>=2.)
    result={'primitive_version':UPRIGHT_VERSION,'upright_carry_verified':good,
            'duration_s':reference['duration_s'],'actual_geometry':geometry,
            'planned_waist_gravity_nm':reference['final_robot_waist_gravity_nm'],
            'rgbd_estimated_initial_bottom_m':estimated_bottom,'planned_palm_lift_m':palm_lift,
            'root_pose_overridden':False,'object_truth_used_for_commands':False}
    save(session.output/'upright_carry_receipt.json',result)
    if not good:raise ValueError('Upright carry not verified: '+str(result))
    session.upright_carry_ready=True
    return result


def blend_walking_targets(anchor, decoded, upper, mask, elapsed_s):
    phase=float(np.clip(elapsed_s/4.,0.,1.));alpha=10*phase**3-15*phase**4+6*phase**5
    goal=np.asarray(decoded).copy();goal[mask]=np.asarray(upper)[mask]
    return (1-alpha)*np.asarray(anchor)+alpha*goal


def stabilized_upper_reference(reference,names,quaternion,anchor_quaternion):
    result=np.asarray(reference).copy()
    current=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]]).as_euler('xyz')
    anchor=Rotation.from_quat(np.asarray(anchor_quaternion)[[1,2,3,0]]).as_euler('xyz')
    for component,joint in [(0,'waist_roll_joint'),(1,'waist_pitch_joint')]:
        index=names.index(joint)
        result[index]=np.clip(result[index]-(current[component]-anchor[component]),-.50,.50)
    return result


class CarryServo(UpperBodyServo):
    full_body_pd=False
    loaded_sonic_carry=True

    def __init__(self,names,hand_names,*,activated_at,motor_anchor,grip_goal=10.,initial_grip=None,anchor_quaternion=None):
        super().__init__(names,hand_names,include_arms=True,activated_at=activated_at)
        self.anchor=np.asarray(motor_anchor).copy();self.ticks=0;self.support=None
        self.grip_goal=float(grip_goal);self.grip_filtered=np.asarray(initial_grip or [0.,0.],dtype=float)
        self.force_gradient=np.zeros(29)
        self.anchor_quaternion=np.asarray([1.,0.,0.,0.]if anchor_quaternion is None else anchor_quaternion).copy()

    def set_grip_forces(self,forces):
        self.grip_filtered+=.04*(np.asarray(forces)-self.grip_filtered)

    def motor_targets(self,decoded,current_q,quaternion,current_hand,*,time_s):
        q=np.asarray(current_q)
        if self.ticks%10==0 or self.support is None:
            self.robot.set_measured(np.r_[np.zeros(3),quaternion],q[self.order])
            self.robot.data.qpos[self.hand_adr]=current_hand;self.robot.data.qvel[:]=0.
            mujoco.mj_forward(self.robot.model,self.robot.data)
            self.support={'joint_torque':self.robot.data.qfrc_bias[self.robot.vadr].copy()}
            self.force_gradient=grip_force_gradient(self.robot)
        self.ticks+=1
        order=[self.robot.joint_names.index(n)for n in self.names]
        command=float(np.clip(self.grip_goal+(self.grip_goal-min(self.grip_filtered)),0.,14.))if self.grip_goal else 0.
        gravity=self.support['joint_torque'][order];grip=command*self.force_gradient[order]
        stabilized=stabilized_upper_reference(self.reference,self.names,quaternion,self.anchor_quaternion)
        upper=stabilized+(gravity+grip+self.kd*self.reference_dq)/self.kp
        target=blend_walking_targets(self.anchor,decoded,upper,self.mask,time_s-self.activated_at)
        self.last={'version':VERSION,'controlled_joint_names':list(self.names),
            'physical_reference':self.reference.tolist(),'virtual_pd_target':target.tolist(),
            'actual_joint_q_before':q.tolist(),'grip_force_goal_n':self.grip_goal,
            'filtered_grip_forces_n':self.grip_filtered.tolist(),'grip_force_command_n':command,
            'sonic_leg_outputs_used':True,'lower_motor_targets_modified':time_s-self.activated_at<4.,
            'external_force_applied':False,'root_pose_overridden':False}
        self.last['imu_compensated_physical_reference']=stabilized.tolist()
        return target


def enable_carry_walking(session, *, nominal_upper=False):
    from pathlib import Path
    from g1_table4.sonic import JOINT_NAMES,KP,KD,reorder_joints
    from g1_controller_diagnostics.planner import SonicPlanner,build_inputs,valid_frames
    from g1_controller_diagnostics.planner_tracking import context_from_actual,resample_native
    from .control import project_native_reference
    from .run import save
    ep=session.ep
    if getattr(ep.upper_body_servo,'loaded_sonic_carry',False):return {'already_active':True}
    support=ep.robot_support.read(ep.data)
    _,packet=session.observation();geometry=packet['robot_fk']['hug_geometry']
    if (not support['both_feet_loaded']or support['root_height_m']<.72 or
        abs(geometry['torso_forward_lean_deg'])>12. or ep.palm_grip_dwell_s<2.):
        raise ValueError('Stand upright with a current full-palm grasp before SONIC carry handoff')
    old=ep.upper_body_servo;order=[JOINT_NAMES.index(n)for n in ep.body_joint_names]
    anchor=ep.body_q+(ep.data.ctrl[ep.body_actuators]+KD[order]*ep.body_dq)/KP[order]
    servo=CarryServo(ep.body_joint_names,ep.hand_joint_names,activated_at=float(ep.data.time),
        motor_anchor=anchor,grip_goal=old.grip_goal,initial_grip=old.grip_filtered.tolist(),anchor_quaternion=ep.data.qpos[3:7])
    ep.upper_body_servo=servo;ep.controller_name=VERSION
    if nominal_upper and not isinstance(session.policy,LegInputAdapter):
        session.policy=LegInputAdapter(session.policy);ep.controller=session.policy
    session.planner=session.planner or SonicPlanner(Path(__file__).resolve().parents[1]/'assets/sonic_native_planner/planner_sonic.onnx')
    context,_=context_from_actual(ep.native_times,ep.native_states)
    inputs=build_inputs(context,mode=0,height=-1.,seed=0)
    raw=dict(zip((o['name']for o in session.planner.outputs),session.planner.session.run(None,inputs)))
    refs=resample_native(valid_frames(raw['mujoco_qpos'],raw['num_pred_frames']),hold_s=4.)
    q=np.stack([reorder_joints(row,JOINT_NAMES,ep.body_joint_names)for row in refs['joint_q_sonic']])
    q,_=project_native_reference(q,ep.model.jnt_range[ep._body_ids])
    native=q.copy()if nominal_upper else None
    q[:,servo.mask]=session.last_q[servo.mask]
    session.phase='carry handoff | smooth SONIC legs, maintained palm squeeze'
    session._path(q,quat=refs['root_quat_wxyz'],sonic_reference_q=native)
    result={'primitive_version':VERSION,'current_palm_grasp_preserved':bool(ep.palm_grip_dwell_s>=2.),
            'root_pose_overridden':False,'sonic_leg_outputs_used':True,
            'nominal_upper_inputs_for_leg_policy':nominal_upper,'agent_receives_real_robot_state':True,
            'support':ep.robot_support.read(ep.data)}
    save(session.output/'carry_handoff_receipt.json',result)
    if ep.done or not result['current_palm_grasp_preserved']:raise ValueError('Loaded SONIC handoff lost stable grasp')
    return result
