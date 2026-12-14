"""Full official G1 command FK, independent of achieved state and task objects.

Only local precomputation imports MuJoCo. The training host consumes the resulting
RGB uint8 arrays; no simulator or achieved camera/root pose is needed there.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def validate_schema(schema):
    fields=tuple(schema.get('fields43', ()))
    if (schema.get('name')!='g1_semantic_joint43_v1' or len(fields)!=43 or len(set(fields))!=43
            or list(fields)!=list(schema.get('joint29_names', []))+list(schema.get('hand14_names', []))
            or len(schema['joint29_names'])!=29 or len(schema['hand14_names'])!=14):
        raise ValueError('Expected named G1 semantic43 schema: body29 + hand14')
    return fields


class CommandPoseRenderer:
    """Robot-only meshes, a fixed root, and one canonical external camera.

    The root is the official XML home pose, never a measured or planned root.
    Camera and lights are world-fixed constants. Only all 43 named commanded
    joint angles enter mj_forward; mj_step is never used by this renderer.
    """
    def __init__(self, schema, *, asset_root=None):
        os.environ.setdefault('MUJOCO_GL','egl')
        import mujoco
        self.mujoco=mujoco
        fields=validate_schema(schema)
        assets=Path(asset_root) if asset_root else Path(__file__).resolve().parents[2]/'G1-box-transfer/assets/menagerie/unitree_g1'
        xml=assets/'g1_with_hands.xml'
        root=ET.parse(xml).getroot()
        root.find('compiler').set('meshdir',str(assets/'assets'))
        world=root.find('worldbody')
        position=np.array([1.8,-2.2,1.35]); target=np.array([0.,0.,.78])
        back=position-target; back/=np.linalg.norm(back)
        right=np.cross([0.,0.,1.],back); right/=np.linalg.norm(right)
        up=np.cross(back,right)
        ET.SubElement(world,'camera',name='g1_command_canonical',pos=' '.join(map(str,position)),
                      xyaxes=' '.join(map(str,np.r_[right,up])),fovy='38')
        ET.SubElement(world,'light',pos='2 -3 4',dir='-2 3 -4',diffuse='.8 .8 .8',ambient='.45 .45 .45')
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.data=mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model,self.data,0)
        self.fixed_qpos=self.data.qpos.copy()
        self.qadr=np.array([self.model.joint(name).qposadr[0] for name in fields])
        if self.model.nq!=50 or self.model.njnt!=44:
            raise ValueError('Expected robot-only free-base G1 with 43 physical joints')
        self.definition={'schema':'g1_command_canonical_mesh_v1','input_fields':list(fields),
            'root_source':'fixed_xml_home_pose','root_pose7':self.fixed_qpos[:7].tolist(),
            'camera_position':position.tolist(),'camera_target':target.tolist(),'fovy':38.,
            'size':[224,224],'objects':False,'achieved_state':False,
            'xml_sha256':sha256(xml),'mesh_digest':canonical_digest({str(p.relative_to(assets)):sha256(p)
                for p in sorted((assets/'assets').rglob('*')) if p.is_file()}),
            'mujoco_version':mujoco.__version__}
        self.digest=canonical_digest(self.definition)
        self.renderer=mujoco.Renderer(self.model,height=224,width=224)

    def render(self, reference43):
        reference=np.asarray(reference43,dtype=np.float64)
        if reference.shape!=(43,) or not np.isfinite(reference).all():
            raise ValueError('Expected finite 43D issued/proposed G1 commands')
        self.data.qpos[:]=self.fixed_qpos
        self.data.qpos[self.qadr]=reference
        self.data.qvel[:]=0.
        self.mujoco.mj_forward(self.model,self.data)
        self.renderer.update_scene(self.data,camera='g1_command_canonical')
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
