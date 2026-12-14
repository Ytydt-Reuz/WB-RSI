"""Contact-constrained inverse dynamics through the original joint actuators.

The free base is a tracking target, never assigned to the simulated robot. All
achieved states still come from the original MuJoCo integration and motor limits.
"""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from . import fixed_sole_preparation
from .quasistatic_lift import QuasistaticServo,grip_force_gradient

VERSION='measured_point_contact_inverse_dynamics_palm_carry_v2'


def carry_task_targets(robot,joint_goal,root_goal):
    """Forward kinematics of commanded robot references in independent data."""
    m=robot.model
    if not hasattr(robot,'_carry_target_data'):robot._carry_target_data=mujoco.MjData(m)
    desired=robot._carry_target_data;desired.qpos[:]=robot.data.qpos
    desired.qpos[:7]=root_goal;desired.qpos[robot.qadr]=joint_goal
    desired.qvel[:]=0.;mujoco.mj_forward(m,desired)
    result={}
    for side in('left','right'):
        sid=m.site(side+'_palm_center').id
        result[side]={'position':desired.site_xpos[sid].copy(),
                      'rotation':desired.site_xmat[sid].reshape(3,3).copy()}
    result['torso_rotation']=desired.xmat[m.body('torso_link').id].reshape(3,3).copy()
    result['com_position']=desired.subtree_com[m.body('pelvis').id].copy()
    result['feet']={}
    for side in('left','right'):
        sid=m.site(side+'_sole').id
        result['feet'][side]={'position':desired.site_xpos[sid].copy(),
            'rotation':desired.site_xmat[sid].reshape(3,3).copy()}
    return result


def root_pose_path(poses,reference):
    from scipy.interpolate import BSpline
    poses=np.asarray(poses);degree=min(3,len(poses)-1)
    interior=np.linspace(0.,1.,len(poses)-degree+1)[1:-1]
    knots=np.r_[np.zeros(degree+1),interior,np.ones(degree+1)]
    t=reference['time_s']/reference['duration_s'];u=10*t**3-15*t**4+6*t**5
    return np.c_[BSpline(knots,poses[:,:3],degree)(u),reference['quat']]


def ground_contact_points(episode):
    """Read robot foot/floor tactile contacts, without inspecting object state."""
    m,d=episode.model,episode.data;support=episode.robot_support;points=[]
    for i,c in enumerate(d.contact[:d.ncon]):
        if support.floor not in(c.geom1,c.geom2):continue
        g=int(c.geom2 if c.geom1==support.floor else c.geom1)
        side=next((s for s,geoms in support.sole_geoms.items()if g in geoms),None)
        if side is None:continue
        force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force)
        if force[0]<=.1:continue
        bid=support.feet[side];rotation=d.xmat[bid].reshape(3,3)
        local=rotation.T@(c.pos-d.xpos[bid]);anchor=c.pos.copy();anchor[2]=0.
        points.append({'side':side,'body_local_point':local,'world_anchor':anchor})
    return points


def solve_dynamics(robot,velocity,joint_goal,joint_velocity,root_goal,feet,*,grip_n=10.,payload_kg=.35,hand_wrenches=None,foot_contacts=None):
    m,d=robot.model,robot.data;cols=robot.cols;n=len(cols);nf=len(feet);nu=29
    d.qvel[:]=0.;d.qvel[cols]=velocity;mujoco.mj_forward(m,d)
    mass=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
    mass=mass[np.ix_(cols,cols)];bias=(d.qfrc_bias-d.qfrc_passive)[cols].copy()
    # The asset has 0.3 Nm joint frictionloss. Omitting it lets a low-inertia
    # free ankle stop many degrees short during slow placement. Compensate
    # only the known bounded joint friction, through the same effort limits.
    friction=np.zeros(n)
    friction[6:]=m.dof_frictionloss[robot.vadr]*np.tanh(
        (np.asarray(joint_goal)-d.qpos[robot.qadr])/.0003+np.asarray(joint_velocity)/.03)
    bias+=friction
    external=np.zeros(n);palms=robot.palm_positions();axis=palms['left']-palms['right'];axis/=np.linalg.norm(axis)
    jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
    for side,sign in [('left',1.),('right',-1.)]:
        mujoco.mj_jacSite(m,d,jp,jr,m.site(side+'_palm_center').id)
        if hand_wrenches is None:
            force=sign*grip_n*axis+np.array([0.,0.,-.5*payload_kg*9.81]);moment=np.zeros(3)
        else:
            measured=np.asarray(hand_wrenches[side]);force=measured[:3].copy();moment=measured[3:].copy()
            current_pressure=max(0.,sign*float(force@axis))
            force+=sign*(grip_n-current_pressure)*axis
        external+=jp[:,cols].T@force+jr[:,cols].T@moment
    jac=[];contact_acc=[];rotations=[];point_world=[]
    if foot_contacts is not None:
        foot_contacts=[p for p in foot_contacts if p['side']in feet]
        if set(p['side']for p in foot_contacts)!=set(feet):
            raise ValueError('Selected stance foot has no measured ground contact')
        for p in foot_contacts:
            bid=m.body(p['side']+'_ankle_roll_link').id
            position=d.xpos[bid]+d.xmat[bid].reshape(3,3)@np.asarray(p['body_local_point'])
            mujoco.mj_jac(m,d,jp,jr,position,bid);j=jp[:,cols].copy()
            jac.append(j);point_world.append(position)
            contact_acc.append(80.*(np.asarray(p['world_anchor'])-position)-18.*(j@velocity))
    else:
        for side,anchor in feet.items():
            sid=m.site(side+'_sole').id;mujoco.mj_jacSite(m,d,jp,jr,sid)
            j=np.vstack([jp[:,cols],jr[:,cols]]);rotation=d.site_xmat[sid].reshape(3,3).copy()
            position_error=np.asarray(anchor['position'])-d.site_xpos[sid]
            angle_error=Rotation.from_matrix(np.asarray(anchor['rotation'])@rotation.T).as_rotvec()
            jac.append(j);rotations.append(rotation)
            contact_acc.append(np.r_[100.*position_error,100.*angle_error]-20.*(j@velocity))
    jac=np.vstack(jac);force_dim=len(jac)
    # Several points on one rigid sole have redundant acceleration rows. Keep
    # their independent modes: an edge constrains five modes, a sole six.
    u,singular,_=np.linalg.svd(jac,full_matrices=False);basis=u[:,singular>1e-7]
    contact_jac=basis.T@jac;contact_goal=basis.T@np.concatenate(contact_acc)
    current=Rotation.from_quat(d.qpos[[4,5,6,3]])
    goal=Rotation.from_quat(np.asarray(root_goal)[[4,5,6,3]])
    angle=(current.inv()*goal).as_rotvec()
    upper=np.array([name.startswith('waist_')or any(k in name for k in ('shoulder','elbow','wrist'))for name in robot.joint_names])
    proportional=np.where(upper,400.,200.);derivative=np.where(upper,40.,30.)
    acceleration=np.r_[60.*(np.asarray(root_goal)[:3]-d.qpos[:3])-12.*velocity[:3],
        60.*angle-12.*velocity[3:6],proportional*(np.asarray(joint_goal)-d.qpos[robot.qadr])+derivative*(np.asarray(joint_velocity)-velocity[6:])]
    acceleration=np.clip(acceleration,-200.,200.)
    variables=n+force_dim+nu
    selection=np.zeros((n,nu));selection[6:]=np.eye(nu)
    dynamics=np.hstack([mass,-jac.T,-selection])
    contact=np.hstack([contact_jac,np.zeros((len(contact_jac),force_dim+nu))])
    rows=[dynamics,contact];low=[external-bias,contact_goal];high=[external-bias,contact_goal]
    if foot_contacts is not None:
        for index in range(len(foot_contacts)):
            transform=np.zeros((3,variables));offset=n+index*3
            transform[:,offset:offset+3]=np.eye(3)
            rows.append(transform[2:3]);low.append(np.array([0.]));high.append(np.array([600.]))
            for component in(0,1):
                for sign in(-1.,1.):
                    rows.append((sign*transform[component]-.6*transform[2])[None])
                    low.append(np.array([-np.inf]));high.append(np.array([0.]))
        if nf==2:
            for side in feet:
                normal=np.zeros((1,variables))
                for index,p in enumerate(foot_contacts):
                    if p['side']==side:normal[0,n+3*index+2]=1.
                rows.append(normal);low.append(np.array([35.]));high.append(np.array([600.]))
    for index,rotation in enumerate(rotations):
        transform=np.zeros((6,variables));offset=n+index*6
        transform[:3,offset:offset+3]=rotation.T;transform[3:,offset+3:offset+6]=rotation.T
        rows.append(transform[2:3]);low.append(np.array([1.]));high.append(np.array([600.]))
        for component,scale in [(0,.6),(1,.6),(3,.025),(4,.07),(5,.015)]:
            for sign in [-1.,1.]:
                rows.append((sign*transform[component]-scale*transform[2])[None]);low.append(np.array([-np.inf]));high.append(np.array([0.]))
    from g1_table4.sonic import EFFORT_LIMIT,JOINT_NAMES
    efforts=np.asarray([EFFORT_LIMIT[JOINT_NAMES.index(name)]for name in robot.joint_names])
    torque=np.zeros((nu,variables));torque[:,-nu:]=np.eye(nu)
    rows.append(torque);low.append(-efforts);high.append(efforts)
    # Predict joint positions over a short braking horizon. Torque limits alone
    # do not prevent an inverse-dynamics task from leaning on a joint stop.
    horizon=.15;bounds=m.jnt_range[robot.jids];actual=d.qpos[robot.qadr]
    next_free=actual+horizon*velocity[6:]
    acceleration_limits=np.zeros((nu,variables));acceleration_limits[:,6:n]=np.eye(nu)
    rows.append(acceleration_limits)
    low.append(2.*(bounds[:,0]+.001-next_free)/horizon**2)
    high.append(2.*(bounds[:,1]-.001-next_free)/horizon**2)
    weights=np.r_[np.full(6,20.),np.ones(29),np.full(force_dim,1e-5),np.full(nu,1e-4)]
    desired=np.r_[acceleration,np.zeros(force_dim+nu)]
    hessian=np.diag(weights);linear=-weights*desired
    targets=carry_task_targets(robot,joint_goal,root_goal)
    def cartesian_task(j,target,weight):
        nonlocal hessian,linear
        hessian[:n,:n]+=weight*j.T@j
        linear[:n]-=weight*j.T@np.clip(target,-200.,200.)
    for side in('left','right'):
        sid=m.site(side+'_palm_center').id;mujoco.mj_jacSite(m,d,jp,jr,sid)
        j=jp[:,cols];angular=jr[:,cols]
        cartesian_task(j,180.*(targets[side]['position']-d.site_xpos[sid])-28.*(j@velocity),200.)
        error=Rotation.from_matrix(targets[side]['rotation']@d.site_xmat[sid].reshape(3,3).T).as_rotvec()
        cartesian_task(angular,100.*error-24.*(angular@velocity),20.)
    for side in('left','right'):
        sid=m.site(side+'_sole').id;mujoco.mj_jacSite(m,d,jp,jr,sid)
        j=jp[:,cols];angular=jr[:,cols];target=targets['feet'][side]
        cartesian_task(j,180.*(target['position']-d.site_xpos[sid])-28.*(j@velocity),3000.)
        error=Rotation.from_matrix(target['rotation']@d.site_xmat[sid].reshape(3,3).T).as_rotvec()
        # This is a bounded soft task, not a fictitious contact moment. Two
        # actual edge contacts remain rank five until the sole touches down.
        cartesian_task(angular,120.*error-24.*(angular@velocity),300.)
    bid=m.body('torso_link').id;mujoco.mj_jacBody(m,d,jp,jr,bid);angular=jr[:,cols]
    error=Rotation.from_matrix(targets['torso_rotation']@d.xmat[bid].reshape(3,3).T).as_rotvec()
    cartesian_task(angular,150.*error-25.*(angular@velocity),300.)
    bid=m.body('pelvis').id;mujoco.mj_jacSubtreeCom(m,d,jp,bid);j=jp[:2,cols]
    cartesian_task(j,80.*(targets['com_position'][:2]-d.subtree_com[bid,:2])-18.*(j@velocity),3000.)
    matrix=np.vstack(rows);lower=np.concatenate(low);upper=np.concatenate(high)
    solver=osqp.OSQP();solver.setup(P=sparse.csc_matrix(np.triu(hessian)),q=linear,
        A=sparse.csc_matrix(matrix),l=lower,u=upper,verbose=False,eps_abs=1e-5,eps_rel=1e-5,
        max_iter=2500,polishing=True)
    result=solver.solve(raise_error=False)
    values=matrix@result.x;violation=float(max(np.max(lower-values),np.max(values-upper)))
    if result.info.status_val not in (1,2,7)or not np.isfinite(result.x).all()or violation>.015:
        raise ValueError('Whole-body dynamics cannot satisfy physical constraints: '+result.info.status+f'; violation={violation:.5g}')
    forces=result.x[n:n+force_dim]
    wrenches=forces.reshape(nf,6)if foot_contacts is None else np.zeros((nf,6))
    if foot_contacts is not None:
        for p,position,force in zip(foot_contacts,point_world,forces.reshape(-1,3)):
            index=list(feet).index(p['side']);sid=m.site(p['side']+'_sole').id
            wrenches[index,:3]+=force
            wrenches[index,3:]+=np.cross(position-d.site_xpos[sid],force)
    answer={'torque_nm':result.x[-nu:],'acceleration':result.x[:n],
        'contact_wrenches_world':wrenches,'constraint_violation':violation,'solver_status':result.info.status}
    if foot_contacts is not None:answer['point_forces_world']=forces.reshape(-1,3)
    return answer


class WholeBodyCarryServo(QuasistaticServo):
    inverse_dynamics_carry=True

    def __init__(self,*args,root_goal,feet,motor_torque_anchor,preparation_mode=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.root_goal=np.asarray(root_goal).copy();self.foot_anchors=feet
        self.torque_anchor=np.asarray(motor_torque_anchor).copy();self.solution=None
        self.velocity_damping[:]=0.;self.balance_enabled=False
        self.hand_wrenches=None;self.foot_contacts=None
        self.preparation_mode = bool(preparation_mode)
        self.touchdown_foot = None
        self.effective_support_sides = None

    def set_foot_contacts(self,points):self.foot_contacts=points

    def set_hand_wrenches(self,wrenches):
        self.hand_wrenches={s:np.asarray(v).copy()for s,v in wrenches.items()}

    def set_root_target(self,root_pose):self.root_goal=np.asarray(root_pose).copy()

    def set_support(self,sides,preferred=None):
        self.support_sides=tuple(sides);self.preferred_support=preferred;self.solution=None
        self.robot.set_measured(np.r_[self.measured_root_position,self.last_quaternion],self.last_body_q[self.order])
        for side in sides:
            if side not in self.foot_anchors:
                position=self.robot.foot_positions()[side];position[2]=0.
                matrix=self.robot.data.site_xmat[self.robot.model.site(side+'_sole').id].reshape(3,3)
                flat=Rotation.from_euler('z',Rotation.from_matrix(matrix).as_euler('xyz')[2]).as_matrix()
                self.foot_anchors[side]={'position':position,'rotation':flat}
        self.foot_anchors={s:self.foot_anchors[s]for s in sides}

    def enable_carry_damping(self,**kwargs):pass

    def motor_targets(self,decoded,current_q,quaternion,current_hand,*,time_s):
        self.last_quaternion=np.asarray(quaternion).copy();self.last_body_q=np.asarray(current_q).copy()
        if self.ticks%5==0 or self.solution is None:
            self.robot.set_measured(np.r_[self.measured_root_position,quaternion],np.asarray(current_q)[self.order])
            self.robot.data.qpos[self.hand_adr]=current_hand
            command=float(np.clip(self.grip_goal+(self.grip_goal-min(self.grip_filtered)),0.,14.))if self.grip_goal else 0.
            velocity=np.r_[self.base_velocity,self.measured_dq[self.order]]
            feet = self.foot_anchors
            contacts = self.foot_contacts
            if self.touchdown_foot is not None:
                contacts = contacts if contacts is not None else []
                measured_sides = {point['side'] for point in contacts}
                if len(feet) == 2 and set(feet) - measured_sides == {self.touchdown_foot}:
                    # The landed sole can briefly unweight while its pose is
                    # tracked. Leave only the measured primary support active.
                    feet = {side: anchor for side, anchor in feet.items() if side in measured_sides}
            arguments = (self.robot, velocity, self.reference[self.order], self.reference_dq[self.order],
                         self.root_goal, feet)
            feedback = {'grip_n': command, 'payload_kg': .35 if self.grip_goal else 0.,
                        'hand_wrenches': self.hand_wrenches}
            if self.preparation_mode:
                self.solution = fixed_sole_preparation.solve_dynamics(*arguments, **feedback)
            else:
                self.solution = solve_dynamics(*arguments, **feedback, foot_contacts=contacts)
            self.effective_support_sides = tuple(feet)
        self.ticks+=1
        order=[self.robot.joint_names.index(n)for n in self.names]
        tau=self.solution['torque_nm'][order]
        t=float(np.clip((time_s-self.activated_at)/3.,0.,1.));alpha=10*t**3-15*t**4+6*t**5
        tau=(1-alpha)*self.torque_anchor+alpha*tau
        target=np.asarray(current_q)+(tau+self.kd*self.measured_dq)/self.kp
        self.last={'version':fixed_sole_preparation.VERSION if self.preparation_mode else VERSION,
            'preparation_mode':self.preparation_mode,'support_sides':list(self.support_sides),
            'effective_support_sides':list(self.effective_support_sides or self.support_sides),
            'touchdown_foot':self.touchdown_foot,
            'torque_command_nm':tau.tolist(),'constraint_violation':self.solution['constraint_violation'],
            'solver_status':self.solution['solver_status'],'desired_robot_root_pose':self.root_goal.tolist(),
            'physical_reference':self.reference.tolist(),'actual_root_pose_overridden':False,
            'sonic_leg_outputs_used':False,'object_truth_used_for_commands':False,
            'grip_force_goal_n':self.grip_goal,'filtered_grip_forces_n':self.grip_filtered.tolist(),
            'actual_ground_contact_points':None if self.foot_contacts is None else len(self.foot_contacts)}
        self.last['measured_palm_external_wrenches_world']=None if self.hand_wrenches is None else{s:v.tolist()for s,v in self.hand_wrenches.items()}
        return target


def activate_wholebody_carry(session, *, preparation=False):
    from .run import save
    ep = session.ep
    old = ep.upper_body_servo
    active = getattr(old, 'inverse_dynamics_carry', False)
    if active and old.preparation_mode == preparation:
        return
    if active and preparation:
        raise ValueError('Fixed-sole preparation cannot be entered from the loaded controller')
    session.observation();robot=session.robot
    support=ep.robot_support.read(ep.data)
    if not support['both_feet_loaded']:raise ValueError('Whole-body carry handoff needs both loaded feet')
    if active:
        # The previous physical torques are the start of the new command blend.
        # Root and joint values below seed tracking references only.
        limits = ep.model.jnt_range[ep._body_ids]
        measured = np.clip(ep.body_q, limits[:, 0], limits[:, 1])
        root = ep.data.qpos[:7].copy()
        old.preparation_mode = False
        old.solution = None
        old.foot_contacts = None
        old.activated_at = float(ep.data.time)
        old.torque_anchor = ep.data.ctrl[ep.body_actuators].copy()
        old.set_reference(measured, np.zeros(29))
        old.set_root_target(root)
        ep.controller_name = VERSION
        session.last_q = measured.copy()
        session.root_ref = root[3:].copy()
        session.phase = 'whole-body carry | fixed-sole to measured-contact torque blend'
        session.execute('hold', {'seconds': 3.})
        save(session.output / 'wholebody_loaded_handoff.json', {
            'from': fixed_sole_preparation.VERSION, 'to': VERSION, 'torque_blend_s': 3.,
            'grip_force_goal_n': old.grip_goal, 'physical_state_overridden': False})
        return
    feet={s:{'position':p.copy(),'rotation':robot.data.site_xmat[robot.model.site(s+'_sole').id].reshape(3,3).copy()}for s,p in robot.foot_positions().items()}
    servo=WholeBodyCarryServo(ep.body_joint_names,ep.hand_joint_names,activated_at=float(ep.data.time),
        motor_anchor=ep.body_q.copy(),motor_torque_anchor=ep.data.ctrl[ep.body_actuators].copy(),
        root_goal=robot.data.qpos[:7],feet=feet,grip_goal=old.grip_goal,initial_grip=old.grip_filtered.tolist(),
        preparation_mode=preparation)
    ep.upper_body_servo=servo;ep.controller_name=fixed_sole_preparation.VERSION if preparation else VERSION
    session.last_q=ep.body_q.copy();session.root_ref=ep.data.qpos[3:7].copy()
    session.phase='whole-body carry | continuous constrained dynamics handoff'
    session.execute('hold',{'seconds':4.})
    save(session.output/'wholebody_handoff.json',{'version':ep.controller_name,'original_effort_limits':True,
        'root_reference_is_target_only':True,'object_pose_used':False,'preparation_mode':preparation,
        'contact_constraints':'physical force/friction/sole CoP' if preparation else 'measured ground point forces and friction'})
