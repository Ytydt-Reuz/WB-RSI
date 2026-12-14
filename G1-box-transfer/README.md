# WB-RSI G1 box transfer

This directory contains the MuJoCo Unitree G1 floor-to-table box-transfer simulation. A floating-base G1 approaches the box with SONIC, squats and grasps it with both palms, stands, walks while carrying it, and releases it onto the table. DeepSeek Flash reads the robot camera, and DeepSeek Pro generates a policy that can invoke the included verified skill through `execute_skill`. The physics evaluator determines success from measured lifting, grasp, transport, release, and settling.

## Simulation video

In round 18, the policy called `execute_skill` once. The skill ran 19 actions, including the approach, two-handed lift, carry, and release. World Model Planning was disabled for this run.

[![G1 approaches, lifts, carries, and places the box in MuJoCo at 4× playback](media/box-transfer-4x.gif)](media/box-transfer-4x.mp4?raw=true)

**[Watch the full transfer at 4× speed (MP4, 3 min 07 s)](media/box-transfer-4x.mp4?raw=true)**

The preview shows selected moments from one successful full-body simulation. The left panel shows the external view and the right panel shows the G1’s camera. The full video covers all 748.55 seconds of simulated motion without cuts.

## Prerequisites

Use Linux and Python 3.12. ONNX inference uses the CPU. MuJoCo needs an EGL-capable graphics stack for the robot RGB-D camera, including in runs without video. On Ubuntu, the relevant packages are `libegl1`, `libgl1`, and a working Mesa or NVIDIA driver. `ffmpeg` is needed only with `--video`.

From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MUJOCO_GL=egl
python fetch_sonic.py
```

`fetch_sonic.py` downloads the original GEAR-SONIC encoder, decoder, planner, and observation configuration from the pinned [NVIDIA model revision](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f) and checks their SHA-256 hashes. Allow roughly 865 MB for the downloaded weights. The G1 XML and referenced meshes are included.

## Run a transfer

Use your own key from the [DeepSeek API platform](https://api-docs.deepseek.com/). Read it into the shell without echoing it or putting it in command history:

```bash
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
printf '\n'
export DEEPSEEK_API_KEY
python -m g1_deepseek_rsi.evolve --root runs/box_demo --rounds 1
```

The defaults are `deepseek-flash` for vision, `deepseek-v4-pro` for policy generation and post-run consolidation, and `https://api.deepseek.com` as the base URL. Set `DEEPSEEK_FLASH_MODEL`, `DEEPSEEK_PRO_MODEL`, or `DEEPSEEK_BASE_URL` to use another compatible configuration. Flash receives the robot-camera image. Pro receives the structured visual report and other public observations as text.

The included seed is one distilled and verified box-transfer skill, initialized from prior runs. With live Pro, the runner generates code, executes it, and consolidates measured outcomes between rounds. Set `--rounds` to the desired number when starting a new run. Reuse that output directory and the same parameters to resume a run. To run the recorded successful policy instead of asking Pro to generate and review code, use a separate directory:

```bash
python -m g1_deepseek_rsi.evolve --root runs/box_replay --rounds 1 \
  --policy-file examples/verified_policy.py
```

Replay still uses live Flash observations and integrates MuJoCo physics from the initial scene. Add `--video` to either command for a full-length recording. The default writes results without video. Read `rounds/round_001/result.json` for the verified outcome, `attempt_001/policy.py` for the code, and `attempt_001/execution/macro_calls.json` for the skill invocation and its completion. Allow several GB of free disk space for long runs, which record controller and state traces.

## Scene and controller settings

| Setting | Value |
|---|---|
| Box depth × width × height | 0.16 × 0.32 × 0.24 m |
| Box mass and sliding friction | 0.35 kg and 1.6 |
| Box center on the floor | 0.72 m forward from the reset origin |
| Table center and top height | 2.10 m forward and 0.42 m high |
| Physics and reference rates | 500 Hz and 50 Hz |
| Default physics budget | 900 s |
| Active perception | Supported viewpoint adjustment and a fresh RGB-D measurement when the box geometry is cropped during placement |

See [`scenario.py`](g1_deepseek_rsi/scenario.py) for the box layout and [`scene.py`](g1_table4/scene.py) for the MuJoCo scene and cameras. The controller is calibrated for this layout. SONIC handles the unloaded approach, and contact-constrained whole-body control handles the loaded rise, carry, and placement. The historical successful sequence took about 748.55 simulated seconds.

## World Model Planning

To enable [World Model Planning](g1_deepseek_rsi/world_model_planning.py) during live policy generation, supply a trained checkpoint and a Python adapter. Both options are off by default. Start a new run directory when changing the adapter, checkpoint or code version.

```bash
python -m g1_deepseek_rsi.evolve --root runs/box_planning --rounds 1 \
  --world-model-checkpoint /path/to/box.ckpt \
  --world-model-adapter my_box_model:load
```

Implement `load(checkpoint_path)` in your own importable `my_box_model` module. Return a callable with the signature `predict(*, rgb_path, observation, candidates, output)`. It receives the current camera image path, public observation, verified programs keyed by skill ID and an output directory.

Return a dictionary of predicted outcomes keyed by candidate ID, with up to 1,000 characters per outcome. Return `{}` to abstain. The agent uses these summaries to choose a program. The simulator verifies the executed motion and placement.

The code follows the existing [WB-RSI license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the robot assets and SONIC components.
