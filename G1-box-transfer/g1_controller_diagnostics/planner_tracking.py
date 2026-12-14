"""Resample issued native planner references for box-transfer control."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from g1_table4.sonic import JOINT_NAMES
from .planner import NATIVE_JOINT_NAMES


def resample_native(frames, *, input_hz=30.,output_hz=50.,hold_s=10.):
    frames=np.asarray(frames,dtype=float)
    if frames.ndim!=2 or frames.shape[1]!=36 or len(frames)<2 or not np.isfinite(frames).all():
        raise ValueError('Expected finite native root7+joint29 motion')
    if min(input_hz,output_hz)<=0 or hold_s<0:raise ValueError('Invalid reference rates/duration')
    source_times=np.arange(len(frames))/input_hz
    n_moving=int(np.ceil(source_times[-1]*output_hz))+1
    times=np.arange(n_moving+round(hold_s*output_hz))/output_hz
    clipped=np.minimum(times,source_times[-1])
    native_joint=np.stack([np.interp(clipped,source_times,frames[:,7+j]) for j in range(29)],axis=1)
    order=[NATIVE_JOINT_NAMES.index(name) for name in JOINT_NAMES]
    q=native_joint[:,order]
    rotations=Rotation.from_quat(frames[:,[4,5,6,3]])
    quat_xyzw=Slerp(source_times,rotations)(clipped).as_quat()
    quat=quat_xyzw[:,[3,0,1,2]]
    dq=np.zeros_like(q);dq[:-1]=np.diff(q,axis=0)*output_hz
    root=np.stack([np.interp(clipped,source_times,frames[:,j]) for j in range(3)],axis=1)
    return {'time_s':times,'joint_q_sonic':q,'joint_dq_sonic':dq,
            'root_quat_wxyz':quat,'planned_root_xyz_not_applied':root}


def context_from_actual(times,states):
    times,states=np.asarray(times),np.asarray(states)
    if times.ndim!=1 or states.shape!=(len(times),36) or len(times)<4 or not np.isfinite(states).all():
        raise ValueError('Expected actual time/state stream')
    wanted=times[-1]-np.arange(3,-1,-1)/30.
    indices=np.array([np.argmin(abs(times-t)) for t in wanted])
    selected=times[indices]
    if np.max(abs(selected-wanted))>.00101 or np.any(selected>times[-1]):
        raise ValueError('Insufficient past actual samples for native 30 Hz context')
    return states[indices].copy(),selected.copy()
