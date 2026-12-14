"""Slow feet-supported lifting via robot-only IK and gravity-compensated PD.

This is a separate controller software mode. The original G1 motor gains,
efforts, joint ranges, physical integrator and SONIC weights are unchanged.
SONIC still supplies locomotion; no root/object state or external force is set.
"""
import numpy as np
import mujoco
import osqp
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .upper_servo import UpperBodyServo

VERSION='quasistatic_palm_force_pd_v4_balanced_carry'


def configure_loaded_contacts(session):
    """Explicit loaded-grip numerical profile; materials and motor limits stay fixed."""
    before=int(session.ep.model.opt.noslip_iterations)
    session.ep.model.opt.noslip_iterations=3
    report={'from_noslip_iterations':before,'to_noslip_iterations':3,
            'material_parameters_changed':False,'phase':'seated palm grasp before lift'}
    if getattr(session,'output',None) is not None:
        from .run import save
        save(session.output/'loaded_contact_solver.json',report)
    if before!=3:
        session.phase='palm grip | settle loaded contact solver'
        session._path(np.tile(session.last_q,(25,1)))
    return report


def grip_force_gradient(robot):
    """Equal opposing motor-generated forces along the robot's hand-to-hand axis."""
    palms=robot.palm_positions();axis=palms['left']-palms['right'];axis/=np.linalg.norm(axis)
    jacobians=[]
    for side in ('left','right'):
        jp=np.zeros((3,robot.model.nv))
        mujoco.mj_jacSite(robot.model,robot.data,jp,None,robot.model.site(side+'_palm_center').id)
        jacobians.append(jp[:,robot.vadr])
    return -axis@(jacobians[0]-jacobians[1])


def support_load(robot, *, sides=('left','right'), preferred=None,balance_slack_m=0.):
    m,d=robot.model,robot.data;matrices=[];rotations=[]
    if not sides or len(set(sides))!=len(sides)or any(s not in ('left','right')for s in sides):
        raise ValueError('At least one distinct physical support foot is required')
    for side in sides:
        sid=m.site(side+'_sole').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
        mujoco.mj_jacSite(m,d,jp,jr,sid);matrices.append(np.vstack([jp,jr]))
        rotations.append(d.site_xmat[sid].reshape(3,3).copy())
    jac=np.vstack(matrices);base=jac[:,:6].T;gravity=d.qfrc_bias.copy()
    rows=[];lo=[];hi=[]
    for foot,rotation in enumerate(rotations):
        transform=np.zeros((6,6*len(sides)));transform[:3,foot*6:foot*6+3]=rotation.T
        transform[3:,foot*6+3:foot*6+6]=rotation.T
        rows.append(transform[2]);lo.append(1.);hi.append(600.)
        for component,scale in ((0,.6),(1,.6),(3,.025),(4,.07),(5,.015)):
            for sign in (-1.,1.):
                rows.append(sign*transform[component]-scale*transform[2]);lo.append(-np.inf);hi.append(0.)
    if isinstance(preferred,str) and preferred=='com_projection':
        if len(sides)==2:
            points=robot.foot_positions();a=points[sides[0]][:2];span=points[sides[1]][:2]-a
            com=d.subtree_com[m.body('pelvis').id,:2]
            fraction=float(np.clip((com-a)@span/max(span@span,1e-8),0.,1.))
            fractions=np.array([1-fraction,fraction])
        else:fractions=np.ones(1)
    else:fractions=np.asarray([1. if preferred is None else preferred.get(s,0.)for s in sides])
    if fractions.sum()<=0. or np.any(fractions<0.):raise ValueError('Positive support load allocation required')
    target=np.zeros(6*len(sides));target[np.arange(len(sides))*6+2]=m.body_mass.sum()*9.81*fractions/fractions.sum()
    weights=np.tile([.0001]*3+[.01]*3,len(sides))
    if not 0.<=balance_slack_m<=.03:raise ValueError('Dynamic sole moment allowance must remain bounded')
    tolerance=np.r_[np.zeros(3),np.full(3,m.body_mass.sum()*9.81*balance_slack_m)]
    if len(sides)==1:
        # One sole has a square, nonsingular wrench transform. Solve directly,
        # then saturate only physical sole moments for bounded dynamic balance.
        # This avoids an ill-conditioned iterative QP at swing touchdown.
        wrench=np.linalg.solve(base,gravity[:6]);rotation=rotations[0]
        local=np.r_[rotation.T@wrench[:3],rotation.T@wrench[3:]]
        if not 1.<=local[2]<=600. or max(abs(local[:2]))>.6*local[2]+1e-5:
            raise ValueError('No feasible single-sole force allocation')
        for index,scale in [(3,.025),(4,.07),(5,.015)]:local[index]=np.clip(local[index],-scale*local[2],scale*local[2])
        wrench=np.r_[rotation@local[:3],rotation@local[3:]]
        residual=base@wrench-gravity[:6]
        if np.any(abs(residual)>tolerance+1e-4):raise ValueError('No feasible single-sole gravity allocation within dynamic moment bounds')
        return {'joint_torque':gravity[robot.vadr]-jac[:,robot.vadr].T@wrench,
                'wrenches':wrench,'local_wrenches':[local],'base_residual':residual}
    penalty=np.diag([.01]*6)if balance_slack_m else np.zeros((6,6))
    hessian=np.diag(weights)+base.T@penalty@base
    linear=-weights*target-base.T@penalty@gravity[:6]
    constraints=np.vstack([base,rows]);lower=np.r_[gravity[:6]-tolerance,lo];upper=np.r_[gravity[:6]+tolerance,hi]
    solver=osqp.OSQP();solver.setup(P=sparse.csc_matrix(hessian),q=linear,
        A=sparse.csc_matrix(constraints),l=lower,u=upper,
        verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=5000,polishing=True)
    result=solver.solve(raise_error=False)
    values=constraints@result.x
    violation=float(max(np.max(lower-values),np.max(values-upper)))
    # Iteration limits can leave a physically feasible wrench while the tiny
    # load-sharing objective has not met its dual tolerance. Check all actual
    # force/CoP/balance constraints before accepting such a bounded solve.
    if result.info.status_val not in (1,2,7)or not np.isfinite(result.x).all()or violation>.005:
        raise ValueError('No feasible sole-supported gravity allocation: '+result.info.status+f'; max constraint violation={violation:.6g}')
    wrench=result.x
    return {'joint_torque':gravity[robot.vadr]-jac[:,robot.vadr].T@wrench,
            'wrenches':wrench,'local_wrenches':[np.r_[r.T@wrench[i*6:i*6+3],r.T@wrench[i*6+3:i*6+6]]for i,r in enumerate(rotations)],
            'base_residual':base@wrench-gravity[:6],
            'solver_status':result.info.status,'maximum_constraint_violation':violation}


class QuasistaticServo(UpperBodyServo):
    full_body_pd=True

    def __init__(self,names,hand_names,*,activated_at,motor_anchor,grip_goal=0.,initial_grip=None):
        super().__init__(names,hand_names,include_arms=True,activated_at=activated_at)
        self.anchor=np.asarray(motor_anchor).copy();self.ticks=0;self.support=None
        self.grip_goal=float(grip_goal);self.grip_filtered=np.array(initial_grip or [0.,0.],dtype=float)
        self.force_gradient=np.zeros(29)
        self.support_sides=('left','right');self.preferred_support=None
        self.velocity_damping=np.zeros(29);self.measured_dq=np.zeros(29)
        self.balance_reference=np.array([1.,0.,0.,0.]);self.balance_enabled=False
        self.balance_slack_m=0.
        self.measured_root_position=np.zeros(3);self.balance_com_target=np.zeros(2);self.com_balance_enabled=False
        self.previous_com=np.zeros(3);self.com_velocity=np.zeros(3);self.previous_com_time=None
        self.base_velocity=np.zeros(6)

    def set_grip_forces(self,forces):
        self.grip_filtered+=.04*(np.asarray(forces)-self.grip_filtered)

    def set_support(self,sides,preferred=None):
        self.support_sides=tuple(sides);self.preferred_support=preferred;self.support=None

    def enable_carry_damping(self,*,root_reference=None):
        self.velocity_damping=np.array([35. if 'ankle_'in n else 15. if any(k in n for k in ('hip_','knee_'))else
            5. if n.startswith('waist_')else 0. for n in self.names])
        if root_reference is not None:
            self.balance_reference=np.asarray(root_reference,dtype=float).copy();self.balance_enabled=True
            self.balance_slack_m=.03

    def set_base_position(self,position):
        self.measured_root_position=np.asarray(position).copy()

    def set_base_velocity(self,velocity):
        self.base_velocity=np.asarray(velocity).copy()

    def set_com_target(self,com_xy):
        self.balance_com_target=np.asarray(com_xy,dtype=float).copy();self.com_balance_enabled=True

    def set_joint_velocity(self,velocity):
        self.measured_dq=np.asarray(velocity).copy()

    def motor_targets(self,decoded,current_q,quaternion,current_hand,*,time_s):
        q=np.asarray(current_q)
        if self.ticks%10==0 or self.support is None:
            self.robot.set_measured(np.r_[self.measured_root_position,quaternion],q[self.order])
            self.robot.data.qpos[self.hand_adr]=current_hand;self.robot.data.qvel[:]=0.
            mujoco.mj_forward(self.robot.model,self.robot.data);self.support=support_load(self.robot,sides=self.support_sides,
                preferred=self.preferred_support,balance_slack_m=self.balance_slack_m)
            self.force_gradient=grip_force_gradient(self.robot)
            com=self.robot.data.subtree_com[self.robot.model.body('pelvis').id].copy()
            if self.previous_com_time is not None and time_s>self.previous_com_time:
                self.com_velocity+=.2*((com-self.previous_com)/(time_s-self.previous_com_time)-self.com_velocity)
            self.previous_com=com;self.previous_com_time=float(time_s)
        self.ticks+=1
        order=[self.robot.joint_names.index(n)for n in self.names]
        gravity=self.support['joint_torque'][order]
        command=float(np.clip(self.grip_goal+(self.grip_goal-min(self.grip_filtered)),0.,14.))if self.grip_goal else 0.
        grip_torque=command*self.force_gradient[order]
        damping=-self.velocity_damping*(self.measured_dq-self.reference_dq)
        balance=np.zeros(29)
        if self.balance_enabled:
            actual=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]])
            desired=Rotation.from_quat(self.balance_reference[[1,2,3,0]])
            tilt=(actual*desired.inv()).as_rotvec()
            loads=np.array([max(0.,w[2])for w in self.support['local_wrenches']]);loads/=max(loads.sum(),1.)
            for side,fraction in zip(self.support_sides,loads):
                balance[self.names.index(side+'_ankle_roll_joint')]=fraction*120.*np.clip(tilt[0],-.12,.12)
                balance[self.names.index(side+'_ankle_pitch_joint')]=fraction*60.*np.clip(tilt[1],-.12,.12)
                balance[self.names.index(side+'_hip_yaw_joint')]=fraction*np.clip(12.*tilt[2]+2.*self.base_velocity[5],-2.,2.)
                if self.com_balance_enabled:
                    error=self.previous_com[:2]-self.balance_com_target
                    correction=280.*error+60.*self.com_velocity[:2]
                    balance[self.names.index(side+'_ankle_roll_joint')]-=fraction*np.clip(correction[1],-15.,15.)
                    balance[self.names.index(side+'_ankle_pitch_joint')]+=fraction*np.clip(correction[0],-15.,15.)
        virtual=self.reference+(gravity+grip_torque+damping+balance+self.kd*self.reference_dq)/self.kp
        t=float(np.clip((time_s-self.activated_at)/3.,0.,1.));alpha=10*t**3-15*t**4+6*t**5
        target=(1-alpha)*self.anchor+alpha*virtual
        self.last={'version':VERSION,'blend_fraction':alpha,'physical_reference':self.reference.tolist(),
            'controlled_joint_names':list(self.names),'virtual_pd_target':target.tolist(),
            'actual_joint_q_before':q.tolist(),'support_wrenches':self.support['wrenches'].tolist(),
            'base_gravity_residual':self.support['base_residual'].tolist(),
            'lower_motor_targets_modified':True,'external_force_applied':False,'root_pose_overridden':False}
        self.last['support_sides']=list(self.support_sides)
        self.last['additional_velocity_damping_nm_s_per_rad']=self.velocity_damping.tolist()
        self.last['imu_ankle_balance_torque_nm']=balance.tolist()
        self.last['com_balance_target_xy_m']=self.balance_com_target.tolist()if self.com_balance_enabled else None
        self.last['robot_com_xyz_m']=self.previous_com.tolist()
        self.last.update(grip_force_goal_n=self.grip_goal,filtered_grip_forces_n=self.grip_filtered.tolist(),
                         grip_force_command_n=command,grip_motor_torque_nm=grip_torque.tolist())
        return target


def activate(session,*,grip_force_goal=None):
    ep=session.ep
    if getattr(ep.upper_body_servo,'inverse_dynamics_carry',False):
        if grip_force_goal is not None and abs(ep.upper_body_servo.grip_goal-grip_force_goal)>1e-8:
            from .grip import ramp_palm_pressure
            ramp_palm_pressure(session,float(grip_force_goal))
        return
    already=isinstance(ep.upper_body_servo,QuasistaticServo)
    if already and (grip_force_goal is None or ep.upper_body_servo.grip_goal==grip_force_goal):return
    support=ep.robot_support.read(ep.data)
    if not support['both_feet_loaded'] or not support['heels_and_toes_down']:
        raise ValueError('Quasistatic handoff needs double-foot sole support')
    from g1_table4.sonic import JOINT_NAMES,KP,KD
    order=[JOINT_NAMES.index(n)for n in ep.body_joint_names]
    anchor=ep.body_q+(ep.data.ctrl[ep.body_actuators]+KD[order]*ep.body_dq)/KP[order]
    old=session.last_q.copy();limits=ep.model.jnt_range[ep._body_ids]
    reference=old.copy()if already else np.clip(ep.body_q,limits[:,0]+.002,limits[:,1]-.002)
    from .palm_lift import hand_contact_report
    contact=hand_contact_report(ep);grip_goal=4.5 if contact['palm_support_verified']else 0.
    if grip_force_goal is not None:grip_goal=float(grip_force_goal)
    for i,n in enumerate(ep.body_joint_names):
        if n.startswith('waist_'):reference[i]=old[i]
        elif any(k in n for k in ('shoulder','elbow','wrist')):reference[i]=np.clip(ep.body_q[i],limits[i,0]+.002,limits[i,1]-.002)
    ep.upper_body_servo=QuasistaticServo(ep.body_joint_names,ep.hand_joint_names,
        activated_at=float(ep.data.time),motor_anchor=anchor,grip_goal=grip_goal,
        initial_grip=[sum(contact['forces_n'][s].values())for s in ('left','right')])
    ep.controller_name=VERSION;session.last_q=reference
    session.root_ref=ep.data.qpos[3:7].copy();session.phase='double foot | smooth full-body PD handoff'
    session._path(np.tile(reference,(200,1)))


def solve_supported_legs(robot,*,height,waist_pitch,com_xy,orientation,iterations=160):
    m,d=robot.model,robot.data
    moving=[i for i,n in enumerate(robot.joint_names)if any(k in n for k in ('hip_','knee_','ankle_')) or n=='waist_pitch_joint']
    moving=np.asarray(moving);cols=np.r_[np.arange(6),robot.vadr[moving]]
    lower,upper=m.jnt_range[robot.jids[moving]].T
    jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);pelvis=m.body('pelvis').id
    for _ in range(iterations):
        mujoco.mj_forward(m,d);mat=[];errors=[]
        for side in ('left','right'):
            sid=m.site(side+'_sole').id;mujoco.mj_jacSite(m,d,jp,jr,sid)
            mat.extend([50*jp[:,cols].copy(),10*jr[:,cols].copy()])
            errors.extend([50*(robot.feet[side]-d.site_xpos[sid]),10*Rotation.from_matrix(
                robot.foot_rotations[side]@d.site_xmat[sid].reshape(3,3).T).as_rotvec()])
        mujoco.mj_jacSubtreeCom(m,d,jp,pelvis);mat.append(25*jp[:2,cols].copy());errors.append(25*(com_xy-d.subtree_com[pelvis,:2]))
        mujoco.mj_jacBody(m,d,jp,jr,pelvis);mat.extend([15*jp[2:3,cols].copy(),10*jr[:,cols].copy()])
        current=Rotation.from_quat(d.qpos[[4,5,6,3]]);target=Rotation.from_quat(np.asarray(orientation)[[1,2,3,0]])
        errors.extend([np.array([15*(height-d.qpos[2])]),10*(target*current.inv()).as_rotvec()])
        wi=robot.joint_names.index('waist_pitch_joint');row=np.zeros((1,len(cols)));row[0,6+list(moving).index(wi)]=5
        mat.append(row);errors.append(np.array([5*(waist_pitch-d.qpos[robot.qadr[wi]])]))
        for contact,bids,_ in robot._nonhand_contacts():
            if contact.dist>=.003:continue
            j1=np.zeros_like(jp);j2=np.zeros_like(jp)
            mujoco.mj_jac(m,d,j1,None,contact.pos,bids[0]);mujoco.mj_jac(m,d,j2,None,contact.pos,bids[1])
            mat.append((50*(contact.frame[:3]@(j2-j1))[cols])[None]);errors.append(np.array([50*(.003-contact.dist)]))
        lo=np.full(len(cols),-.06);hi=np.full(len(cols),.06)
        lo[6:]=np.maximum(lo[6:],lower+.002-d.qpos[robot.qadr[moving]])
        hi[6:]=np.minimum(hi[6:],upper-.002-d.qpos[robot.qadr[moving]])
        a=np.vstack(mat);b=np.concatenate(errors)
        delta=lsq_linear(np.vstack([a,np.eye(len(cols))*.06]),np.r_[b,np.zeros(len(cols))],bounds=(lo,hi),tol=1e-8,max_iter=80).x
        velocity=np.zeros(m.nv);velocity[cols]=delta;mujoco.mj_integratePos(m,d.qpos,velocity,1.)
        if max(abs(delta))<1e-6:break
    mujoco.mj_forward(m,d)
    return {'joint_q':d.qpos[robot.qadr].copy(),'planned_root_pose':d.qpos[:7].copy(),
            'foot_error_m':max(np.linalg.norm(robot.foot_positions()[s]-robot.feet[s])for s in robot.feet),
            'com_error_m':float(np.linalg.norm(d.subtree_com[pelvis,:2]-com_xy)),
            'height_error_m':abs(float(d.qpos[2])-height),**robot.pose_diagnostics()}


def execute_supported_lift(session,*,hold_s=3.):
    from g1_table4.sonic import reorder_joints
    from .palm_lift import smooth_reference
    from .run import save
    activate(session)
    if session.ep.done:raise ValueError('Physical support failed during handoff')
    # Empty-handed operator checks are allowed; a loaded actor call has already
    # passed the palm gate. Do not continue a loaded rise after losing the box.
    if getattr(session,'palm_grasp_active',False):
        from .palm_lift import hand_contact_report
        if not hand_contact_report(session.ep)['palm_support_verified']:
            raise ValueError('Palm contact was lost during controller handoff')
    session.observation();r=session.robot
    r.feet=r.foot_positions();r.foot_rotations={s:r.data.site_xmat[r.model.site(s+'_sole').id].reshape(3,3).copy()for s in r.feet}
    com=r.data.subtree_com[r.model.body('pelvis').id,:2].copy();goal_com=np.mean(list(r.feet.values()),axis=0)[:2]
    h=float(r.data.qpos[2]);wp=float(r.data.qpos[r.model.joint('waist_pitch_joint').qposadr[0]])
    initial_rotation=Rotation.from_quat(r.data.qpos[[4,5,6,3]]);euler=initial_rotation.as_euler('xyz');euler[:2]=0
    end_rotation=Rotation.from_euler('xyz',euler);rotvec=(end_rotation*initial_rotation.inv()).as_rotvec()
    commands=[session.last_q.copy()];quats=[session.root_ref.copy()];diagnostics=[];roots=[r.data.qpos[:7].copy()]
    arm=[i for i,n in enumerate(session.ep.body_joint_names)if any(k in n for k in ('shoulder','elbow','wrist'))]
    for f in np.linspace(0.,1.,31)[1:]:
        height=h+f*(.70-h);tuck=float(np.clip((height-h-.08)/.24,0.,1.))
        quat=(Rotation.from_rotvec(f*rotvec)*initial_rotation).as_quat()[[3,0,1,2]]
        result=solve_supported_legs(r,height=height,waist_pitch=wp+(3*tuck*tuck-2*tuck**3)*(.20-wp),
            com_xy=(1-f)*com+f*goal_com,orientation=quat)
        info={k:result[k]for k in ['foot_error_m','com_error_m','height_error_m','collision_free','maximum_self_penetration_m']}
        diagnostics.append(info)
        if result['foot_error_m']>.005 or result['com_error_m']>.015 or result['height_error_m']>.025 or not result['collision_free']:
            save(session.output/'supported_lift_plan.json',diagnostics);raise ValueError('Supported leg IK rejected: '+str(info))
        command=reorder_joints(result['joint_q'],r.joint_names,session.ep.body_joint_names)
        command[arm]=session.last_q[arm];commands.append(command);quats.append(result['planned_root_pose'][3:7]);roots.append(result['planned_root_pose'].copy())
    reference=smooth_reference(np.asarray(commands),np.asarray(quats),duration_s=20. if h<.33 else 14.,max_speed=.3,max_acceleration=.5)
    np.savez_compressed(session.output/'supported_lift_reference.npz',**reference,root_pose_overridden=False)
    save(session.output/'supported_lift_plan.json',diagnostics)
    session.phase='slow supported lift | full body PD, fixed grip arms'
    from .wholebody_carry import root_pose_path
    root_targets=root_pose_path(roots,reference)if getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False)else None
    session._path(reference['q'],reference['dq'],reference['quat'],root_targets=root_targets)
    if not session.ep.done:session.execute('hold',{'seconds':hold_s})
    return {'primitive_version':VERSION,'duration_s':reference['duration_s'],
        'actual_root_height_m':float(session.ep.data.qpos[2]),'root_pose_overridden':False,
        'lower_motor_targets_modified':True,'arm_joint_references_preserved':True}


def forward_hinge_for_reach(session, *, lower_m=0.):
    """Feet-supported hip hinge gives the shoulder reach to grasp the box centre."""
    from .palm_lift import smooth_reference
    from .run import save
    from g1_table4.sonic import reorder_joints
    session.observation();r=session.robot
    r.feet=r.foot_positions();r.foot_rotations={s:r.data.site_xmat[r.model.site(s+'_sole').id].reshape(3,3).copy()for s in r.feet}
    height=float(r.data.qpos[2]);end_height=max(.35,height-lower_m)
    com=r.data.subtree_com[r.model.body('pelvis').id,:2].copy()
    end_com=com.copy();end_com[0]=min(com[0]+.015,np.mean([p[0]for p in r.feet.values()])+.05)
    original=Rotation.from_quat(r.data.qpos[[4,5,6,3]]);euler=original.as_euler('xyz')
    target_euler=euler.copy();target_euler[1]=min(euler[1]+.14,.32)
    change=(Rotation.from_euler('xyz',target_euler)*original.inv()).as_rotvec()
    waist=float(session.last_q[session.ep.body_joint_names.index('waist_pitch_joint')])
    commands=[session.last_q.copy()];quats=[session.root_ref.copy()];details=[]
    arm=[i for i,n in enumerate(session.ep.body_joint_names)if any(k in n for k in ('shoulder','elbow','wrist'))]
    for f in np.linspace(.1,1.,10):
        quat=(Rotation.from_rotvec(f*change)*original).as_quat()[[3,0,1,2]]
        result=solve_supported_legs(r,height=(1-f)*height+f*end_height,waist_pitch=waist,com_xy=(1-f)*com+f*end_com,orientation=quat)
        if result['foot_error_m']>.005 or result['com_error_m']>.015 or not result['collision_free']:
            raise ValueError('Supported forward hinge is not kinematically feasible')
        q=reorder_joints(result['joint_q'],r.joint_names,session.ep.body_joint_names);q[arm]=session.last_q[arm]
        commands.append(q);quats.append(result['planned_root_pose'][3:7]);details.append({k:result[k]for k in ['foot_error_m','com_error_m','height_error_m']})
    reference=smooth_reference(np.array(commands),np.array(quats),duration_s=5.,max_speed=.3,max_acceleration=.5)
    np.savez_compressed(session.output/'forward_hinge_reach_reference.npz',**reference,root_pose_overridden=False)
    session.phase='supported hip hinge | shoulder reach, both soles fixed'
    session._path(reference['q'],reference['dq'],reference['quat']);save(session.output/'forward_hinge_reach_plan.json',details)
