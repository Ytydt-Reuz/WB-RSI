"""Causal semantic43 boundary around original WanActionTextToVideo 1.3B."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import sys

import numpy as np

from .world_model_dataset import normalize_rgb,load_tensor


@dataclass
class ObservedHistory:
    frames:list
    command_reference43:np.ndarray
    frame_time_s:np.ndarray
    anchor_time_s:float


def build_inference_example(observation,candidate_time_s,candidate_reference43,condition_rgb,condition_reference43):
    """Candidate times are ends of executed/proposed 20ms intervals.

    A 50Hz proposal starts at anchor+.02, never anchor+.00. Thus a future
    frame at anchor+.1 uses command4, whose interval ends at that instant.
    A 10Hz subsequence is accepted only when it carries those same end-aligned
    command references; there is no achieved-state argument in this interface.
    """
    times=np.asarray(observation.frame_time_s,dtype=np.float64)
    refs=np.asarray(observation.command_reference43,dtype=np.float64)
    anchor=float(observation.anchor_time_s)
    if (len(observation.frames)!=61 or times.shape!=(61,) or refs.shape!=(61,43)
            or not np.isfinite(times).all() or not np.isfinite(refs).all()
            or not np.isfinite(anchor) or anchor<0
            or not np.allclose(times,np.maximum(0.,anchor+np.arange(-60,1)/10),rtol=0,atol=1e-7)):
        raise ValueError('Expected causal 61-frame observed G1 history on padded 10Hz grid')
    future_times=anchor+np.arange(1,21)/10
    ct=np.asarray(candidate_time_s,dtype=np.float64)
    cr=np.asarray(candidate_reference43,dtype=np.float64)
    if (ct.ndim!=1 or not len(ct) or cr.shape!=(len(ct),43) or not np.isfinite(ct).all()
            or not np.isfinite(cr).all() or np.any(np.diff(ct)<=0)
            or ct[0]<=anchor+1e-8
            or not np.allclose((ct-anchor)*50,np.round((ct-anchor)*50),rtol=0,atol=1e-6)
            or ct[0]>future_times[0]+1e-8 or ct[-1]<future_times[-1]-1e-8):
        raise ValueError('Proposed semantic43 commands must use interval-end times and cover the two-second future')
    selected=np.searchsorted(ct,future_times+1e-8,side='right')-1
    future=cr[selected]
    allrefs=np.vstack([refs,future])
    cond=np.asarray(condition_rgb)
    if (cond.shape!=(81,224,224,3) or cond.dtype!=np.uint8
            or not np.array_equal(np.asarray(condition_reference43),allrefs)):
        raise ValueError('Robot-only condition packet must match all observed/proposed command43')
    observed=np.stack([normalize_rgb(frame) for frame in observation.frames])
    return {'videos':np.concatenate([observed,np.zeros((20,3,224,224),np.float32)]),
        'conds':np.stack([normalize_rgb(frame) for frame in cond]),
        'history_time_s':times.copy(),'future_time_s':future_times,'command_reference43':allrefs}


def original_algorithm(upstream_root):
    root=Path(upstream_root).resolve()
    sys.path.insert(0,str(root))
    from algorithms.wan.wan_at2v import WanActionTextToVideo
    if Path(inspect.getfile(WanActionTextToVideo)).resolve()!=root/'algorithms/wan/wan_at2v.py':
        raise RuntimeError('World Model Planning import provenance mismatch')
    return WanActionTextToVideo


class G1WorldModel:
    def __init__(self,config_path,checkpoint_path=None,*,device='cuda:0',seed=None):
        import torch
        from omegaconf import OmegaConf
        from g1_world_model_planning.validation import validate_core_config,verify_core
        cfg=OmegaConf.load(config_path)
        validate_core_config(cfg)
        verify_core(cfg.upstream_root)
        if checkpoint_path is not None:
            cfg.algorithm.model.tuned_ckpt_path=str(checkpoint_path)
        self.device=torch.device(device)
        self.seed=int(cfg.training.seed if seed is None else seed)
        self.prompt=load_tensor(cfg.dataset.prompt_path)
        self.negative=load_tensor(cfg.dataset.negative_prompt_path)
        self.algo=original_algorithm(cfg.upstream_root)(cfg.algorithm)
        self.algo.configure_model()
        self.algo.to(device=self.device,dtype=torch.bfloat16).eval()

    def imagine(self,observation,candidate_time_s,candidate_reference43,condition_rgb,condition_reference43):
        import torch
        sample=build_inference_example(observation,candidate_time_s,candidate_reference43,
                                       condition_rgb,condition_reference43)
        batch={'videos':torch.from_numpy(sample['videos'])[None],
            'conds':torch.from_numpy(sample['conds'])[None],'prompt_embeds':self.prompt[None],
            'negative_prompt_embeds':self.negative[None],
            'prompt_embed_len':torch.tensor([len(self.prompt)]),
            'negative_prompt_embed_len':torch.tensor([len(self.negative)])}
        batch={key:value.to(self.device) for key,value in batch.items()}
        index=self.device.index if self.device.index is not None else torch.cuda.current_device()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),torch.random.fork_rng(devices=[index]):
            torch.manual_seed(self.seed)
            prediction=self.algo.predict_seq(batch)
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Non-finite prediction from World Model Planning')
        return (((prediction[0,-20:].float().clamp(-1,1).cpu().numpy()+1.)*127.5)
                .astype(np.uint8).transpose(0,2,3,1))
