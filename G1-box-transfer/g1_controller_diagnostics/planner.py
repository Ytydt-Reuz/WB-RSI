"""Pinned native SONIC kinematic planner for approach and posture references."""
from pathlib import Path
import hashlib

import numpy as np

MODEL_SHA256='39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea'
MODEL_BYTES=773952989
NATIVE_JOINT_NAMES=tuple(
    [f'{side}_{part}_joint' for side in ('left','right') for part in
     ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
    +[f'waist_{part}_joint' for part in ('yaw','roll','pitch')]
    +[f'{side}_{part}_joint' for side in ('left','right') for part in
      ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')])


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for raw in iter(lambda:handle.read(1024*1024),b''):digest.update(raw)
    return digest.hexdigest()


def build_inputs(context, *, mode, height=-1., seed=0):
    context=np.asarray(context,dtype=np.float32)
    if context.shape!=(4,36) or not np.isfinite(context).all():
        raise ValueError('Expected four finite native MuJoCo root7+joint29 frames')
    if not np.allclose(np.linalg.norm(context[:,3:7],axis=1),1.,atol=1e-5,rtol=0.):
        raise ValueError('Expected unit wxyz context root quaternion')
    if int(mode)!=mode or not np.isfinite(height):raise ValueError('Invalid mode or height')
    return {'context_mujoco_qpos':context[None].copy(),
            'target_vel':np.array([-1.],np.float32),'mode':np.array([mode],np.int64),
            'movement_direction':np.zeros((1,3),np.float32),
            'facing_direction':np.array([[1.,0.,0.]],np.float32),
            'height':np.array([height],np.float32),'random_seed':np.array([seed],np.int64),
            'has_specific_target':np.zeros((1,1),np.int64),
            'specific_target_positions':np.zeros((1,4,3),np.float32),
            'specific_target_headings':np.zeros((1,4),np.float32),
            'allowed_pred_num_tokens':np.ones((1,11),np.int64)}


def valid_frames(frames,count):
    frames,count=np.asarray(frames),np.asarray(count)
    if frames.ndim!=3 or frames.shape[0]!=1 or frames.shape[2]!=36 or count.size!=1 or count.dtype.kind not in 'iu':
        raise ValueError('Invalid planner output frame count or qpos shape')
    n=int(count.item())
    if n<1 or n>frames.shape[1]:raise ValueError('Invalid planner output frame count')
    valid=frames[0,:n].copy()
    if not np.isfinite(valid).all():raise ValueError('Nonfinite valid planner frame')
    if not np.allclose(np.linalg.norm(valid[:,3:7],axis=1),1.,atol=1e-3,rtol=0.):
        raise ValueError('Planner output root quaternion is not unit')
    return valid


class SonicPlanner:
    def __init__(self,path):
        path=Path(path)
        if path.stat().st_size!=MODEL_BYTES or file_sha256(path)!=MODEL_SHA256:
            raise ValueError('Native planner differs from the pinned public model')
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.inputs=[{'name':a.name,'shape':a.shape,'type':a.type} for a in self.session.get_inputs()]
        self.outputs=[{'name':a.name,'shape':a.shape,'type':a.type} for a in self.session.get_outputs()]

    def predict(self,context,**kwargs):
        inputs=build_inputs(context,**kwargs)
        if set(inputs)!={a['name'] for a in self.inputs}:raise ValueError('Pinned planner input signature changed')
        outputs=dict(zip((o['name'] for o in self.outputs),self.session.run(None,inputs)))
        return valid_frames(outputs['mujoco_qpos'],outputs['num_pred_frames'])
