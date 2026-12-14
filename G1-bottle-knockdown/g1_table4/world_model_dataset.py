"""RGB and 43-joint command dataset for World Model Planning.

The portable bundle has no evaluator, operator, achieved root/joints, contacts,
object coordinates, success labels or future camera extrinsics.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .world_model_conditioning import sha256, validate_schema

HISTORY_FRAMES=61
FUTURE_FRAMES=20


def normalize_rgb(image):
    if isinstance(image, Image.Image):
        image=np.asarray(image.convert('RGB'))
    image=np.asarray(image)
    if image.shape!=(224,224,3) or image.dtype!=np.uint8:
        raise ValueError('Expected actual 224x224 RGB uint8 image')
    return np.ascontiguousarray(image.transpose(2,0,1),dtype=np.float32)/127.5-1.


def load_tensor(path):
    import torch
    value=torch.load(path,map_location='cpu',weights_only=True)
    if isinstance(value,(list,tuple)) and len(value)==1:
        value=value[0]
    if not isinstance(value,torch.Tensor):
        raise TypeError('Expected official prompt tensor')
    if value.ndim==3 and value.shape[0]==1:
        value=value[0]
    if value.ndim!=2 or value.shape[-1]!=4096:
        raise ValueError('Expected official 4096-channel prompt embedding')
    return value.float()


def safe_rgb_path(inputs, relative):
    if not re.fullmatch(r'rgb/frame_\d{5}\.png',relative):
        raise ValueError('RGB path must belong to the inputs allowlist')
    path=inputs/relative
    if path.is_symlink() or path.resolve().parent!=(inputs/'rgb').resolve():
        raise ValueError('RGB path escapes inputs allowlist')
    return path


def read_model_inputs(inputs, *, verify_images=True):
    """Read exactly schema/calibration/frame records and the five NPZ arrays."""
    inputs=Path(inputs)
    schema=json.loads((inputs/'schema.json').read_text())
    validate_schema(schema)
    camera=json.loads((inputs/'calibration.json').read_text())
    camera={k:camera[k] for k in ('stored_image_size','stored_intrinsic','mount_parent_link',
        'mount_position_m','down_pitch_deg','fovy_deg')}
    if camera['stored_image_size']!=[224,224] or np.shape(camera['stored_intrinsic'])!=(3,3):
        raise ValueError('Expected fixed stored 224x224 camera calibration')
    rows=[json.loads(line) for line in (inputs/'frames.jsonl').read_text().splitlines()]
    with np.load(inputs/'commands_50hz.npz',allow_pickle=False) as archive:
        commands={k:archive[k].copy() for k in ('reference43','time_start_s','time_end_s',
                                              'physics_step_start','physics_step_end')}
    count=len(commands['reference43'])
    end_steps=commands['physics_step_end']
    expected_end=np.arange(1,count+1)*10
    valid_last=(not count or (expected_end[-1]-10<end_steps[-1]<=expected_end[-1]))
    if (commands['reference43'].shape!=(count,43) or not np.isfinite(commands['reference43']).all()
            or not np.array_equal(commands['physics_step_start'],np.arange(count)*10)
            or end_steps.shape!=(count,) or not valid_last
            or not np.array_equal(end_steps[:-1],expected_end[:-1])
            or not np.allclose(commands['time_start_s'],np.arange(count)/50,rtol=0,atol=1e-7)
            or not np.allclose(commands['time_end_s'],end_steps*.002,rtol=0,atol=1e-7)):
        raise ValueError('50Hz semantic43 command alignment failure')
    refs=[]
    for index,row in enumerate(rows):
        expected=None if index==0 else index*5-1
        if (row['frame_index']!=index or row['physics_step']!=index*50
                or abs(row['time_s']-index*.1)>1e-7 or row['command_index']!=expected
                or row['command_origin']!=('initial_reference_only' if not index else 'actually_issued_semantic_reference')):
            raise ValueError('RGB to last-executed-command alignment failure')
        ref=np.asarray(row['command_reference43'],dtype=np.float64)
        if ref.shape!=(43,) or not np.isfinite(ref).all():
            raise ValueError('Invalid 43D frame command')
        if expected is not None and (expected>=count or not np.array_equal(ref,commands['reference43'][expected])):
            raise ValueError('Frame/command reference alignment failure')
        path=safe_rgb_path(inputs,row['rgb'])
        if verify_images:
            if sha256(path)!=row['rgb_sha256']:
                raise ValueError('RGB SHA256 mismatch')
            with Image.open(path) as image:
                if image.size!=(224,224) or image.mode!='RGB':
                    raise ValueError('Expected actual 224x224 RGB PNG')
        refs.append(ref)
    final_step=int(end_steps[-1]) if count else 0
    if not rows or len(rows)!=final_step//50+1:
        raise ValueError('RGB and command counts do not align')
    return {'rows':rows,'frame_time_s':np.array([r['time_s'] for r in rows]),
            'reference43':np.array(refs),'commands':commands,'schema':schema,'camera':camera}


class NumpyG1Dataset:
    def __init__(self,cfg,split='train'):
        self.cfg=cfg
        self.root=Path(cfg['data_root'])
        self.manifest_path=self.root/'manifest.json'
        self.manifest=json.loads(self.manifest_path.read_text())
        if (self.manifest.get('schema')!='g1_world_model_inputs_v1' or self.manifest.get('frame_hz')!=10
                or self.manifest.get('semantic_control_hz')!=50 or self.manifest.get('physics_hz')!=500):
            raise ValueError('Native G1 requires real RGB10Hz/semantic43@50Hz/physics500Hz')
        if (not self.manifest.get('pilot') and
                self.manifest.get('command_time_semantics')!='end_of_executed_interval'):
            raise ValueError('Native G1 command timestamps must denote end_of_executed_interval')
        splits={'train':'training','val':'validation','test':'test','pilot':'pilot'}
        if split not in splits or (split=='pilot' and not cfg.get('allow_pilot',False)):
            raise ValueError('Use explicit episode-level split; pilot requires allow_pilot')
        self.split=split
        rows=self.manifest['episodes']
        names=[r['episode_id'] for r in rows]
        if len(names)!=len(set(names)) or any(not re.fullmatch(r'[a-z0-9_]+',n) for n in names):
            raise ValueError('Episode identifiers must be unique and path-safe')
        if any(row['split'] not in splits.values() for row in rows):
            raise ValueError('Every episode requires a precommitted split')
        self.episode_ids=[r['episode_id'] for r in rows if r['split']==splits[split]]
        self.examples=[]
        stride_s=float(cfg.get('anchor_stride_s',.5)); stride=round(stride_s*10)
        if stride<1 or abs(stride/10-stride_s)>1e-8:
            raise ValueError('Anchor stride must be a positive 0.1-second multiple')
        for name in self.episode_ids:
            data=self._episode(name)
            for anchor in range(0,len(data['frame_time_s'])-20,stride):
                self.examples.append((name,anchor))
        self._episode.cache_clear()
        if not self.examples:
            raise ValueError('No complete two-second windows in the requested split')

    @lru_cache(maxsize=2)
    def _episode(self,name):
        data=read_model_inputs(self.root/'episodes'/name/'inputs',verify_images=False)
        with np.load(self.root/'conditions'/f'{name}.npz',allow_pickle=False) as archive:
            data['condition_rgb']=archive['rgb'].copy()
            reference=archive['reference43']
            digest=str(archive['renderer_digest'].item())
            if (not np.array_equal(reference,data['reference43']) or digest!=self.manifest['renderer_digest']
                    or data['condition_rgb'].shape!=(len(reference),224,224,3)
                    or data['condition_rgb'].dtype!=np.uint8):
                raise ValueError('Precomputed condition/reference43 identity mismatch')
        return data

    def __len__(self):
        return len(self.examples)

    def _window(self,index):
        name,anchor=self.examples[index]
        data=self._episode(name)
        history=np.maximum(0,anchor+np.arange(-60,1))
        future=anchor+np.arange(1,21)
        return name,anchor,data,history,future

    def _frames(self,name,indices):
        data=self._episode(name)
        result=[]
        for i in indices:
            path=safe_rgb_path(self.root/'episodes'/name/'inputs',data['rows'][int(i)]['rgb'])
            with Image.open(path) as image:
                result.append(np.asarray(image.convert('RGB')).copy())
        return result

    def observed_history(self,index):
        from .world_model import ObservedHistory
        name,anchor,data,history,_=self._window(index)
        return ObservedHistory(self._frames(name,history),data['reference43'][history].copy(),
            data['frame_time_s'][history].copy(),float(data['frame_time_s'][anchor]))

    def __getitem__(self,index):
        name,anchor,data,history,future=self._window(index)
        indices=np.r_[history,future]
        return {'videos':np.stack([normalize_rgb(a) for a in self._frames(name,indices)]),
            'conds':np.stack([normalize_rgb(a) for a in data['condition_rgb'][indices]]),
            'episode_id':name,'anchor_index':anchor,'history_frame_indices':history,
            'history_time_s':data['frame_time_s'][history].copy(),
            'future_time_s':data['frame_time_s'][future].copy(),
            'command_reference43':data['reference43'][indices].copy()}


class G1Dataset(NumpyG1Dataset):
    def __init__(self,cfg,split='train'):
        super().__init__(cfg,split)
        self.prompt=load_tensor(cfg['prompt_path'])
        self.negative=load_tensor(cfg['negative_prompt_path'])

    def __getitem__(self,index):
        import torch
        sample=super().__getitem__(index)
        return {'videos':torch.from_numpy(sample['videos']),'conds':torch.from_numpy(sample['conds']),
            'prompt_embeds':self.prompt,'negative_prompt_embeds':self.negative,
            'prompt_embed_len':len(self.prompt),'negative_prompt_embed_len':len(self.negative),
            'anchor_index':sample['anchor_index']}
