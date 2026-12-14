# WB-RSI G1 bottle knockdown in MuJoCo

The Unitree G1 locates a bottle with its torso-mounted RGB-D camera and sweeps it off a stand. On the high stand, G1 first leans back to bring the bottle into view. Each frozen policy succeeded on **10/10 fixed layouts** in full-body MuJoCo simulation, with zero falls and zero invalid episodes.

## Dual-view demonstrations

Each GIF pairs an external view on the left with the robot’s camera on the right. Both show layout `g1_bottle_00` with the same horizontal bottle position. The previews shorten the initial wait and pause briefly at key moments.

### Low support · `standard`

The bottle is visible from the starting pose. G1 measures its position, reaches to the side and sweeps it off the stand.

[![G1 knocking down the bottle on the low stand, shown from outside and through the torso camera.](videos/low-support-dual-view.gif)](videos/deepseek-evaluation.mp4?raw=true)

[Watch all ten layouts](videos/deepseek-evaluation.mp4?raw=true) · [Frozen policy](evidence/verified_policy.json) · [Evaluation records](evidence/deepseek_evaluation.json)

### High support · `high_ap`

The bottle starts above the camera’s view. G1 leans back until three consecutive RGB-D frames agree on its position. The green box marks the lock. G1 then straightens and strikes.

[![G1 leaning back to locate the high bottle, locking onto it and sweeping it off the stand.](videos/high-support-dual-view.gif)](videos/high-ap-evaluation.mp4?raw=true)

[Watch all ten layouts](videos/high-ap-evaluation.mp4?raw=true) · [Frozen policy](evidence/high_ap_policy.json) · [Evaluation records](evidence/high_ap_evaluation.json) · [Active perception](#high-support-and-active-perception)

| Setting | Support height | Initial visibility | Knockdowns | Mean simulated time |
| --- | --- | --- | --- | --- |
| Low · `standard` | 0.92–1.08 m | Visible | 10/10 | 5.411 s |
| High · `high_ap` | 1.31–1.35 m | Hidden | 10/10 | 9.225 s |

## Reproduce the frozen policies

Use Python 3.12 and a MuJoCo-compatible EGL renderer. Run these commands from this directory. Keep the sibling [box-transfer package](../G1-box-transfer/) for the G1 XML, meshes and shared API client.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MUJOCO_GL=egl

python fetch_sonic.py assets/sonic_table4
python evolve.py --backend frozen --policy evidence/verified_policy.json --root runs/frozen
python evolve.py --setting high_ap --backend frozen --policy evidence/high_ap_policy.json --root runs/high_ap
```

Each evaluation runs ten simulations offline. Read `summary.json` for the exact knockdown count, mean simulated time and fall count. The script returns exit code 0 for nine or more knockdowns. Use a new output directory to start a fresh run or reuse the same directory to resume.

## Update the low-support policy with DeepSeek

Set `DEEPSEEK_API_KEY` in the environment. To enter it interactively in Bash, run the following commands.

```bash
read -rs -p "DeepSeek API key " DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
python evolve.py --backend deepseek --rounds 2 --workers 3 --root runs/deepseek
unset DEEPSEEK_API_KEY
```

The first round rotates the initial sweep across ten scenes. After each round, DeepSeek receives RGB-D measurements, action outcomes, prior memory and an empirical ranking of the sweeps. It returns a lesson and a sweep order for each region. The runner validates both orders and saves the final policy before evaluation. SONIC weights stay fixed. The frozen policy runs offline without API calls or world model forecasts.

| Stage | Layout seed | Successes | Outcome |
| --- | --- | --- | --- |
| Exploration | 2026121301 | 10/10 | Two high sweeps missed. Forward sweeps recovered both in the same episode. |
| Second development round | 2026121302 | 9/10 | Two rejected forward plans led to successful side sweeps. One layout had no feasible plan. |
| Frozen evaluation | 2026111601 | 10/10 | Nine side sweeps and one forward sweep succeeded. Two of the side sweeps followed rejected forward plans. |

The [saved policy](evidence/verified_policy.json) tries a forward sweep when the measured lateral distance from the centerline is below 10 cm and a side sweep elsewhere. After an infeasible plan or a miss, the controller checks RGB-D again and tries an unused sweep within the same 30-second episode. The evaluator requires hand contact, loss of support and a bottle center more than 8 cm below the support surface for 0.5 seconds, with valid physics and no fall.

The run directory stores each update in `development_*/update.json`, the final policy in `policy.json` and per-layout results in `evaluation/episodes.json`. To resume after an API error, repeat the command with the same output directory. To rank sweeps locally without an API key, use `--backend local` in a new directory.

## High support and active perception

The `high_ap` setting changes only the support height in each layout. The camera mount, field of view and physical success criteria stay fixed. All 21 RGB samples from reset through the first two seconds must contain zero blue target pixels.

G1 leans backward with bounded waist pitch control while SONIC controls the other body joints. The robot measures the blue bottle through its fixed torso camera at 10 Hz. A lock requires three consecutive RGB-D measurements with at least 200 target pixels each, a four-pixel image margin and a combined position range of at most 18 mm. The planner estimates height from the visible top and a nominal 20 cm bottle height. G1 straightens and starts the sweep within three seconds of locking. A missed sweep requires a new lock. Without a lock the robot stops.

To check the same frozen policy on ten additional layouts, run the following command.

```bash
python evolve.py --setting high_ap --backend frozen --policy evidence/high_ap_policy.json --eval-seed 2026121401 --root runs/high_ap_extra
```

For new policy updates, export `DEEPSEEK_API_KEY` as above and run the following command.

```bash
python evolve.py --setting high_ap --backend deepseek --rounds 2 --workers 3 --root runs/high_ap_learning
```

DeepSeek V4 Pro selects the initial backward pitch magnitude from 0.38, 0.44 and 0.49 radians and ranks the three sweeps for each region. The controller can deepen the bend to 0.49 radians if the view is incomplete. The saved policy uses 0.49 radians and tries a side sweep first in both regions.

| Stage | Seed | Knockdowns | Mean simulated time |
| --- | --- | --- | --- |
| Exploration | 2026121301 | 10/10 | 10.358 s |
| Second development round | 2026121302 | 9/10 | 11.998 s |
| Fixed layouts | 2026111601 | 10/10 | 9.225 s |
| Additional layouts after freezing | 2026121401 | 10/10 | 9.069 s |

G1 located and knocked down all 20 initially hidden bottles across the two evaluation sets, with zero falls and zero invalid episodes.

## World Model Planning

### Replay a recorded decision

In [`g1_bottle_03`](evidence/native_g1.json), the world model predicted the effects of three candidate sweeps in six model calls. The ranking selected the forward sweep, and the G1 knocked the bottle off its support at 5.724 simulated seconds.

- [Knockdown execution](videos/native-g1-knockdown.mp4) pairs a third-person pose replay with the recorded robot camera.
- [World model forecast and execution](videos/native-g1-forecast-vs-execution.mp4) shows the proposed motion, predicted frames, and recorded camera frames side by side.

```bash
python replay.py native-g1 --sonic-dir assets/sonic_table4 --output runs/native_g1
```

The replay ranks the archived predicted frames, executes the selected sweep with SONIC in MuJoCo, and writes the measured outcome to `runs/native_g1/physics_evaluator.json`. Choose a fresh output directory for each replay. After fetching SONIC, you can replay the saved forecasts offline without a predictor checkpoint or API key.

### Generate new forecasts

Live inference requires CUDA, the [upstream world model implementation](https://github.com/XiangchengZhang/world-action-planner/tree/main/world_model), Wan2.1 model assets, prompt embeddings, and a checkpoint trained for the G1's 43 joint commands. The [trial record](evidence/native_g1.json) identifies the step-1800 checkpoint by SHA-256.

Set the local paths in the [G1 configuration template](g1_world_model_planning/config_template.yaml) for the [World Model Planning adapter](g1_table4/world_model.py). The [ranking function](g1_table4/world_model_ranking.py) scores the predicted displacement of the bottle.

The [dataset reader](g1_table4/world_model_dataset.py) accepts manifests with schema `g1_world_model_inputs_v1`. It pairs 10 Hz RGB frames with 50 Hz commands for 29 body and 14 hand joints. The predictor uses 61 history frames and forecasts the next 20 frames.

See the [WB-RSI license](LICENSE) and [third-party notices](../G1-box-transfer/THIRD_PARTY_NOTICES.md). The full-body replay downloader verifies all six files against the [pinned SONIC asset manifest](evidence/sonic_assets.json).
