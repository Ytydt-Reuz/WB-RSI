"""Robot-only swing-leg endpoint IK with a fixed measured floating base."""
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .palm_lift import smooth_reference


def solve_leg_endpoint(robot,side,position,rotation):
    m,d=robot.model,robot.data
    indices=np.array([i for i,n in enumerate(robot.joint_names)if n.startswith(side+'_')and any(k in n for k in ('hip_','knee_','ankle_'))])
    cols=robot.vadr[indices];adr=robot.qadr[indices];limits=m.jnt_range[robot.jids[indices]]
    sid=m.site(side+'_sole').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
    for _ in range(100):
        mujoco.mj_forward(m,d);mujoco.mj_jacSite(m,d,jp,jr,sid)
        error=Rotation.from_matrix(np.asarray(rotation)@d.site_xmat[sid].reshape(3,3).T).as_rotvec()
        a=np.vstack([60*jp[:,cols],8*jr[:,cols],np.eye(len(cols))*.04])
        b=np.r_[60*(np.asarray(position)-d.site_xpos[sid]),8*error,np.zeros(len(cols))]
        lo=np.maximum(-.06,limits[:,0]+.002-d.qpos[adr]);hi=np.minimum(.06,limits[:,1]-.002-d.qpos[adr])
        delta=lsq_linear(a,b,bounds=(lo,hi),tol=1e-8).x
        d.qpos[adr]+=delta
        if max(abs(delta))<1e-6:break
    mujoco.mj_forward(m,d)
    error=float(np.linalg.norm(d.site_xpos[sid]-position))
    angle=float(np.linalg.norm(Rotation.from_matrix(np.asarray(rotation)@d.site_xmat[sid].reshape(3,3).T).as_rotvec()))
    if error>.012 or angle>.045 or not robot.pose_diagnostics()['collision_free']:
        raise ValueError(f'Swing-leg endpoint is unreachable: {error:.4f}m, {angle:.4f}rad')
    return {'joint_q':d.qpos[robot.qadr].copy(),'indices':indices,'position_error_m':error,'angle_error_rad':angle}


def settle_swing_foot(session,side,target,rotation):
    from g1_table4.sonic import reorder_joints
    stages=[];target=np.asarray(target).copy();target[2]=-.001
    for index in range(11):
        support=session.ep.robot_support.read(session.ep.data);foot=support['feet'][side]
        error=np.linalg.norm(np.asarray(foot['sole_xyz_m'])-target)
        if error<.010 and foot['normal_force_n']>1. and foot['sole_tilt_deg']<1.5 and max(foot['heel_clearance_m'],foot['toe_clearance_m'])<.004:
            return {'touchdown_geometry_verified':True,'measured_foot':foot,'corrections':stages}
        wbc=bool(getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False))
        horizontal_error=np.linalg.norm(np.asarray(foot['sole_xyz_m'])[:2]-target[:2])
        if wbc and horizontal_error<.010 and abs(foot['sole_xyz_m'][2])<.008 and foot['normal_force_n']>1. and foot['sole_tilt_deg']<4.:
            # A real light ground contact now exists. Add its physical contact
            # constraint before demanding a fully flat/loaded touchdown.
            session.ep.upper_body_servo.set_support(('left','right'),'com_projection')
            session.phase='supported carry | flatten new ground contact before load transfer'
            session.execute('hold',{'seconds':1.})
            stages.append({'light_contact_then_double_support':True,'before_error_m':float(error)})
            continue
        if index==10:
            from .run import save
            save(session.output/'rejected_touchdown.json',{'side':side,'target':target.tolist(),'foot':foot,'stages':stages})
            raise ValueError('Swing foot did not reach a flat floor touchdown')
        if foot['normal_force_n']<1.:target[2]=max(-.006,target[2]-.001)
        session.observation();robot=session.robot
        desired_position=target.copy()
        if horizontal_error>.006 or foot['sole_tilt_deg']>(4. if wbc else 1.5):
            # Align while airborne; dragging an early-contact toe toward the
            # target merely fights the real floor friction and tilts the foot.
            desired_position[2]=.025
        else:desired_position[2]=max(target[2],foot['sole_xyz_m'][2]-.008)
        measured=reorder_joints(robot.data.qpos[robot.qadr].copy(),robot.joint_names,session.ep.body_joint_names)
        result=solve_leg_endpoint(robot,side,desired_position,rotation)
        desired=reorder_joints(result['joint_q'],robot.joint_names,session.ep.body_joint_names)
        command=session.last_q.copy()
        for j,name in enumerate(session.ep.body_joint_names):
            if name.startswith(side+'_')and any(k in name for k in ('hip_','knee_','ankle_')):
                if getattr(session.ep.upper_body_servo,'inverse_dynamics_carry',False):command[j]=desired[j]
                else:command[j]+=.6*(desired[j]-measured[j])
        limits=session.ep.model.jnt_range[session.ep._body_ids]
        bounded=np.clip(command,limits[:,0]+.002,limits[:,1]-.002)
        saturation=float(max(abs(command-bounded)))
        if saturation>.08:
            raise ValueError('Swing-foot correction would exceed original joint limits')
        reference=smooth_reference(np.stack([session.last_q,bounded]),np.tile(session.root_ref,(2,1)),
            duration_s=1.,max_speed=.3,max_acceleration=.5)
        session.phase='supported carry | closed-loop flat '+side+' touchdown'
        session._path(reference['q'],reference['dq'],reference['quat'])
        if not session.ep.done:session.execute('hold',{'seconds':.6})
        if session.ep.done:raise ValueError('Physical episode stopped during touchdown')
        stages.append({'before_error_m':float(error),'ik_position_error_m':result['position_error_m'],
                       'reference_antiwindup_max_rad':saturation})
    raise ValueError('Flat touchdown feedback budget exhausted')
