"""Fixed-sole inverse dynamics used for the measured deep-palm preparation."""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation


VERSION = 'contact_constrained_inverse_dynamics_palm_carry_v1'


def solve_dynamics(robot,velocity,joint_goal,joint_velocity,root_goal,feet,*,grip_n=10.,payload_kg=.35,hand_wrenches=None):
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
    jac=[];contact_acc=[];rotations=[]
    for side,anchor in feet.items():
        sid=m.site(side+'_sole').id;mujoco.mj_jacSite(m,d,jp,jr,sid)
        j=np.vstack([jp[:,cols],jr[:,cols]]);rotation=d.site_xmat[sid].reshape(3,3).copy()
        position_error=np.asarray(anchor['position'])-d.site_xpos[sid]
        angle_error=Rotation.from_matrix(np.asarray(anchor['rotation'])@rotation.T).as_rotvec()
        jac.append(j);rotations.append(rotation)
        # The gait is slow; velocity damping absorbs the small omitted Jdot*v.
        contact_acc.append(np.r_[100.*position_error,100.*angle_error]-20.*(j@velocity))
    jac=np.vstack(jac)
    current=Rotation.from_quat(d.qpos[[4,5,6,3]])
    goal=Rotation.from_quat(np.asarray(root_goal)[[4,5,6,3]])
    angle=(current.inv()*goal).as_rotvec()
    upper=np.array([name.startswith('waist_')or any(k in name for k in ('shoulder','elbow','wrist'))for name in robot.joint_names])
    proportional=np.where(upper,400.,200.);derivative=np.where(upper,40.,30.)
    acceleration=np.r_[60.*(np.asarray(root_goal)[:3]-d.qpos[:3])-12.*velocity[:3],
        60.*angle-12.*velocity[3:6],proportional*(np.asarray(joint_goal)-d.qpos[robot.qadr])+derivative*(np.asarray(joint_velocity)-velocity[6:])]
    acceleration=np.clip(acceleration,-200.,200.)
    variables=n+6*nf+nu
    selection=np.zeros((n,nu));selection[6:]=np.eye(nu)
    dynamics=np.hstack([mass,-jac.T,-selection])
    contact=np.hstack([jac,np.zeros((6*nf,6*nf+nu))])
    rows=[dynamics,contact];low=[external-bias,np.concatenate(contact_acc)];high=[external-bias,np.concatenate(contact_acc)]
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
    weights=np.r_[np.full(6,20.),np.ones(29),np.full(6*nf,1e-5),np.full(nu,1e-4)]
    desired=np.r_[acceleration,np.zeros(6*nf+nu)]
    matrix=np.vstack(rows);lower=np.concatenate(low);upper=np.concatenate(high)
    solver=osqp.OSQP();solver.setup(P=sparse.diags(weights,format='csc'),q=-weights*desired,
        A=sparse.csc_matrix(matrix),l=lower,u=upper,verbose=False,eps_abs=1e-5,eps_rel=1e-5,
        max_iter=2500,polishing=True)
    result=solver.solve(raise_error=False)
    values=matrix@result.x;violation=float(max(np.max(lower-values),np.max(values-upper)))
    if result.info.status_val not in (1,2,7)or not np.isfinite(result.x).all()or violation>.015:
        raise ValueError('Whole-body dynamics cannot satisfy physical constraints: '+result.info.status+f'; violation={violation:.5g}')
    return {'torque_nm':result.x[-nu:],'acceleration':result.x[:n],
        'contact_wrenches_world':result.x[n:n+6*nf].reshape(nf,6),
        'constraint_violation':violation,'solver_status':result.info.status}
