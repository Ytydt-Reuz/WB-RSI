# G1 tape pushing · Hardware interface

Connect a Unitree G1 to a tabletop tape-pushing task. The goal is to push the tape roll into the marked square with the left hand, then withdraw the hand. The interface pairs camera observations with joint feedback, prepares 50 Hz SONIC reference packets and checks the result after each push.

[![Tape pushing in MuJoCo on the left and the G1 camera view on the right](media/tape-push.gif)](media/tape-push.mp4?raw=true)

[Watch the video (MP4, 12 s)](media/tape-push.mp4?raw=true) · [Open the GIF](media/tape-push.gif)

The left panel shows the MuJoCo simulation. The right panel shows the physical G1’s camera recording.

## Setup

Use Python 3.12. From this directory, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The robot application supplies the synchronized sensor streams, tabletop detector, motion skills, hardware limits and SONIC deployment. Motion, World Model Planning and DeepSeek updates are disabled by default.

## Connect the robot

[Ports](integration.py) connects the application to the task loop. In this example, `synchronizer`, `detector`, `sonic_deployment` and `site_limits` come from your robot application. Call `observe` to read the current target and state without requesting motion.

```python
from pathlib import Path
from g1_io import Frame, State
from integration import Ports, observe, run_round

def read(after_ns):
    image, robot = synchronizer.next_pair_after(after_ns)
    frame = Frame(image.time_ns, image.rgb, image.calibration_id, image.depth_m)
    state = State.from_named(robot.time_ns, robot.names, robot.q, robot.dq, robot.root_wxyz)
    return frame, state

ports = Ports(read, detector.locate, sonic_deployment, site_limits)
frame, state, target = observe(ports, after=-1)
```

| Interface | Application responsibilities |
| --- | --- |
| [Frame and State](g1_io.py) | Return a fresh RGB frame (uint8, H × W × 3), optional registered depth in metres, measured joint positions and velocities, and root orientation. Use one monotonic nanosecond clock for both streams and `ports.clock`. Set a read timeout. |
| [Detection](g1_io.py) | Measure the tape and goal centres in a common tabletop frame aligned with the square. Supply the roll radius, square half-width, confidence and hand clearance. Use metres for distances. Return `None` for ambiguous detections. |
| [Limits](integration.py) | Supply position and speed limits in `BODY29` order, root angular speed, block duration, maximum sample age and skew, calibration ID and detection confidence threshold. |
| [SonicDeployment](integration.py) | Implement `ready`, `plan`, `next_frame_index`, `stream_and_wait` and `stop`. The deployment owns the control connection, balance, watchdog and emergency stop. |

## SONIC reference stream

The planner implements `approach_push`, `short_push` and `recenter_push`. Each skill returns a full-body [Reference](sonic.py) that includes hand withdrawal. The first sample is one tick ahead of the measured state. The adapter validates each block and maps all 29 named body joints to IsaacLab order. Finger posture stays under application control. A locked waist requires a separate adapter.

[sonic.py](sonic.py) encodes one `pose` packet per tick for [SONIC ZMQ protocol v1](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/docs/source/tutorials/zmq.md#protocol-v1--joint-based-encode-mode-0). The [reference packer](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/utils/teleop/zmq/zmq_planner_sender.py) uses a 1280-byte header.

| Field | Format |
| --- | --- |
| `joint_pos`, `joint_vel` | 1 × 29, IsaacLab order (`SONIC29`), rad and rad/s |
| `body_quat` | 1 × 4, root orientation in the deployment frame, wxyz |
| `frame_index` | One increasing int64 per frame, maintained across the session |

Confirm the protocol, G1 variant and heading alignment on site. Before streaming, validate the transition from the held reference, tracking error, balance, hand posture and workspace. Recheck freshness and session identity at dispatch. Stream at 50 Hz under the native watchdog. Return `True` only when controller feedback confirms completion. On timeout, rejection or loss of readiness, interrupt the stream and enter the site's safe hold. Keep emergency stop independent of Python. The task loop calls `stop` on exit.

## Run a round

After commissioning the hardware connection, call `run_round` once per authorized attempt. Reset the scene and check readiness before each new round.

```python
directory = Path.home() / "g1-tape-data/runs/site"
result = run_round(ports, directory, enable_motion=True, update=False)
```

Each push starts with a fresh observation. To confirm success, the loop checks that the entire roll fits inside the square and the hand is clear in two consecutive observations. The roll’s centre relative to the goal must move at most 5 mm between them.

## World Model Planning

Connect a local, action-conditioned predictor to rank the remaining push skills before execution. The [planning interface](world_model_planning.py) accepts a Python callable or a trusted adapter that loads a checkpoint. Keep `ports.world_model = None` to use the saved skill order.

### Collect training pairs

Set `ports.on_transition` to a local callback before a round. For example, collect samples in memory with `ports.on_transition = samples.append` after creating `samples = []`. Once the round finishes and the controller stops, the callback receives one `Transition` for each acknowledged push with a fresh follow-up observation. Leave the callback unset to skip collection.

| Field | Use for training |
| --- | --- |
| `before` | RGB, optional registered depth, measured state, tape and goal geometry before the push |
| `skill`, `reference` | Executed skill name and its 50 Hz command block, including hand withdrawal |
| `after` | Next observed frame, state and measured tape centre in tabletop metres |

Fit your model on the observed transition for each executed push. For a position predictor, use `before` and `reference` as inputs and `after.target.tape_xy` as the training target. For a visual predictor, train on the next image and locate the tape in the predicted image. Split the data by round before fitting. Keep the weights fixed during a deployment.

### Load a trained model

In your own importable `my_tape_model.py`, implement a factory that loads your model and returns a predictor. Replace `load_checkpoint` and `predict_center` with your model's API.

```python
def load(checkpoint_path):
    model = load_checkpoint(checkpoint_path)

    def predict(*, observation, candidates, hz):
        return {
            name: model.predict_center(observation, reference, hz=hz)
            for name, reference in candidates.items()
        }

    return predict
```

Load the model once in the robot application before calling `run_round`.

```python
from world_model_planning import load_world_model

ports.world_model = load_world_model("/path/to/tape.ckpt", "my_tape_model:load")
```

When multiple skills remain, `plan` must produce each candidate without moving the robot or changing controller state. The predictor receives copies of the current observation and validated references. Return one finite `(x, y)` tape centre in metres per candidate, in the same tabletop frame as `Detection.goal_xy`. Return `{}` to keep the current skill order.

The planner selects the largest predicted clearance from the square boundary. Ties follow the current order. The controller checks readiness and observation freshness again before dispatch. A malformed forecast stops the round. Only measured observations confirm success.

## Optional DeepSeek updates

Set `DEEPSEEK_API_KEY` in the environment, optionally set `DEEPSEEK_PRO_MODEL`, and pass `update=True` to `run_round`. The [shared client](../G1-box-transfer/g1_deepseek_rsi/client.py) sends the previous skill order and up to ten outcome summaries after the controller stops. Images and joint states stay local.

DeepSeek ranks the three registered skills for the next round. The loop records outcomes in `episodes.jsonl` and saves validated orders in `memory.json`. An invalid reply leaves the previous order intact. With `update=False`, the loop keeps the current order.
