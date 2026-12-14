"""Original model and inference configuration checks for the G1 adapter."""

from pathlib import Path

from g1_table4.world_model_conditioning import sha256


CORE_HASHES={
    'algorithms/wan/wan_at2v.py':'0f0c86d2cbbbecd93b429fbfa3b521e82b2e36926130c7351ecb33483a281836',
    'algorithms/wan/wan_at2v_base.py':'7f4a0dcf5f43d4efe5971d54ff76b87d94915da9a9687720df04bc0b53b67cfa',
    'algorithms/wan/wan_t2v.py':'ba4187e9832ca71fb3c11c6ac730de68bf17766b29cdff0806290b5688fd8467',
    'algorithms/wan/modules/model.py':'770f71578bf6a1058a858d41e07cdbb6885d8bd54a16348211095ff6a13328ae',
    'algorithms/wan/modules/vae.py':'01020f8475ba9010aa185d756e7febace79a606fd49cfdb3d93ec8a504ea0d70',
    'algorithms/wan/modules/attention.py':'e8b15033cb6edd593b0d4ff7309174c9bfc7f85245a539af696a8e50065ec456'}


def verify_core(root):
    actual={relative:sha256(Path(root)/relative) for relative in CORE_HASHES}
    if actual!=CORE_HASHES:
        raise ValueError('World Model Planning core hash mismatch')
    return {'expected':CORE_HASHES,'actual':actual,'match':True,'root':str(root)}


def validate_core_config(cfg):
    a,d=cfg['algorithm'],cfg['dataset']
    if (a['model']['dim']!=1536 or a['model']['num_layers']!=30 or a['vae']['z_dim']!=16
            or a['n_frames']!=41 or a['max_frames']!=81 or a['hist_len']!=21
            or list(a['hist_steps'])!=list(range(0,61,3)) or a['sample_steps']!=20
            or a['diffusion_forcing']['mode']!='independent_history'
            or not a['diffusion_forcing']['enabled'] or a['diffusion_forcing']['cond_mode']!='concat'
            or d['height']!=224 or d['width']!=224 or d['fps']!=10
            or d['source_control_fps']!=50 or d['physics_hz']!=500
            or a['gradient_checkpointing_rate']<=0):
        raise ValueError('World Model Planning expects 1.3B/VAE16/61+20/20step with native G1 RGB10Hz/command50Hz')
