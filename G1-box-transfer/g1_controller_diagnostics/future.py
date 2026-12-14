"""Development-only known-motion step5 references for the frozen SONIC weights.

The existing live hold path is correct for HumanoidArena. This is a separate
reference-interface experiment, never a repair to the frozen formal bridge.
All joint vectors use SONIC JOINT_NAMES; only already proposed controls enter.
"""
from __future__ import annotations
import numpy as np
from g1_table4.sonic import SonicObservations,SonicPolicy,relative_anchor_rot6d


def sample_window(q,dq,quat,index):
    q,dq,quat=map(np.asarray,(q,dq,quat))
    if q.ndim!=2 or q.shape[1]!=29 or dq.shape!=q.shape or quat.shape!=(len(q),4) or not 0<=index<len(q):
        raise ValueError('Expected known T x 29 q/dq and T x 4 root references')
    raw=index+5*np.arange(10);indices=np.minimum(raw,len(q)-1)
    velocity=dq[indices].copy();velocity[raw>=len(q)]=0.
    return q[indices].copy(),velocity,quat[indices].copy()


class FutureWindowObservations(SonicObservations):
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs);self._window=None;self.last_reference_mode=None

    def set_window(self,q10,dq10,quat10):
        values=[np.asarray(x,dtype=np.float32).copy() for x in (q10,dq10,quat10)]
        if any(a.shape!=s or not np.isfinite(a).all() for a,s in zip(values,((10,29),(10,29),(10,4)))):
            raise ValueError('Known future references require finite (10,29),(10,29),(10,4) arrays')
        if not np.allclose(np.linalg.norm(values[2],axis=1),1.,atol=1e-4):
            raise ValueError('Future root references must be unit wxyz quaternions')
        self._window=values

    def update(self,q,dq,root,omega,ref,ref_dq,ref_root):
        window=self._window;self._window=None
        encoder=super().update(q,dq,root,omega,ref,ref_dq,ref_root)
        self.last_reference_mode='original_latest_hold'
        if window is None:return encoder
        future_q,future_dq,future_quat=window
        if not np.allclose(future_q[0],ref,atol=1e-6) or not np.allclose(future_dq[0],ref_dq,atol=1e-6):
            raise ValueError('Future first row differs from the issued current reference')
        encoder[0,4:294]=future_q.ravel();encoder[0,294:584]=future_dq.ravel()
        anchor=np.stack([relative_anchor_rot6d(root,r) for r in future_quat])
        encoder[0,595:601]=anchor[0];encoder[0,601:661]=anchor.ravel()
        self.last_reference_mode='known_future_step5'
        return encoder


class FutureWindowSonicPolicy(SonicPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.observations=FutureWindowObservations();self.reset()

    def set_window(self,q10,dq10,quat10):
        self.observations.set_window(q10,dq10,quat10)
