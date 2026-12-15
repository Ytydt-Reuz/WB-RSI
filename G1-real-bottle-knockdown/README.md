# G1 bottle knockdown · Hardware interface

A Unitree G1 leans back to find a transparent bottle on a raised platform. It measures the bottle with its head-mounted D435i, straightens up, sweeps the bottle off the platform and looks again.

<p align="center">
  <a href="media/three-panel.mp4?raw=true"><img src="media/three-panel.gif" alt="G1 sweeps a transparent bottle off a platform. The left panel shows the robot, the upper right shows the head camera and the lower right shows a close-up of the hand and bottle."></a>
</p>

<p align="center">
  <a href="media/three-panel.mp4?raw=true">Watch the three-panel demo (MP4, 52 s)</a> ·
  <a href="media/third-person.mp4?raw=true">Third-person view (3:4)</a> ·
  <a href="media/head-camera.mp4?raw=true">Head camera (4:3)</a> ·
  <a href="../G1-bottle-knockdown/">MuJoCo version</a>
</p>

All three panels share one timeline. The left panel shows the external view. The upper right shows the G1's head camera. The lower right magnifies the bottle area from the external view so you can see the contact when the arm blocks the head camera.

The GIF speeds up the approach and withdrawal and shows contact at normal speed. All three MP4s run at real speed without audio. A one-frame gap in the head camera at 47.4 s is preserved in the timing.

| Time (s) | Third-person view | Head camera |
| --- | --- | --- |
| 5–11 | G1 leans back. | The bottle comes into view. The cap is cropped, but both sides of the body and the base are visible. |
| 24–29 | The left hand sweeps the bottle off the platform. | The arm passes in front of the camera. |
| 44–52 | G1 looks up again and returns to standing. | The platform is empty. The camera cannot confirm where the bottle landed. |

In this trial, DeepSeek V4.1 Flash selected the observation posture. Local RGB-D measurements determined the target position. The first feasible skill was `sweep_side`. World Model Planning was off. The external view shows the knockdown, while the onboard verifier reported `unconfirmed`. A missing detection alone cannot establish success.

## Replay the recorded observations

Use Python 3.12. From this directory, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
python -m unittest -v
```

[Replay](replay.py) uses six [registered depth maps](evidence/lock-depth.npz) and the [measured camera poses, intrinsics and detections](evidence/demo.json) from the video. It recomputes two three-frame locks and checks each against the recording. The estimated centres differ by **1.219 mm**. This measures repeatability within one view. The replay reads the skill and outcome from the record. It runs locally with NumPy and makes no robot or model calls.

Each entry in `frames` matches one depth map in acquisition order. `time_s` is the capture time relative to task start. Use `video_time_s` to find the matching head-camera frame. Multiply the stored depth by `depth_scale_m` to get metres.

## Connect the robot

[Ports](integration.py) binds the task to a single G1 session. The application provides the camera, detector, calibrated robot kinematics, skill compiler, balance controller and operator authorization. Keep the same standing reference and coordinate frame throughout the attempt.

```python
from bottle_task import run_task
from integration import ActiveSearch, BottleCamera, Ports
from skills import plan_sweeps


def run_bottle(robot, read_frame, select_view, *, predictor=None, enable_motion=False):
    def plan(target):
        return plan_sweeps(
            target, robot.standing_base_y_m, robot.compile_sweep,
            alternatives=predictor is not None,
        )

    ports = Ports(
        camera=BottleCamera(read_frame),
        begin=robot.begin,
        look=robot.look,
        plan=plan,
        execute=robot.execute,
        return_to_stand=robot.return_to_stand,
        hold=robot.hold,
    )
    search = ActiveSearch(ports, robot.available_views, select_view)
    return run_task(ports, observe=search, world_model=predictor,
                    enable_motion=enable_motion)
```

Motion requires explicit `enable_motion=True` in an authorized application. The application owns the controller connection, frame freshness checks, motion validation, tracking feedback and independent stop controls.

| Interface | Application responsibilities |
| --- | --- |
| `read_frame()` | Return a fresh [Frame](integration.py) with aligned depth in metres, `(fx, fy, cx, cy)`, camera origin and rotation at exposure, and a tuple of `((x0, y0, x1, y1), confidence)` detections. Include RGB for a visual agent. Frame IDs and timestamps in seconds must increase. |
| `begin()` and `available_views()` | Acquire the standing reference and return feasible view names mapped to their pose parameters. Retain the commands locally. |
| `select_view(frame, current, choices, failure)` | Return a candidate name to change viewpoint, the current name to start localization, or `None` to end the search. A retry includes the previous failure and needs a new view. |
| `look(name)` | Move to the registered posture, wait for acknowledgement and make a new frame available. Keep the chosen view available for post-sweep inspection. |
| `compile_sweep(sweep)` | Solve and validate the full motion from the held view and return a [Candidate](bottle_task.py), or `None` if infeasible. Planning leaves the robot stationary. |
| `execute(candidate, lock)` | Check the session, held reference and new lock, then stream the validated blocks and wait for completion through withdrawal. Raise on rejection, timeout or loss of tracking. |
| `return_to_stand()` and `hold()` | Restore the standing reference on normal completion. Repeated returns must be harmless. Interrupt the stream and hold on error. |

## Active perception

[ActiveSearch](integration.py) starts from `standing` and permits two view changes per attempt. A visual agent chooses among locally registered poses. Applications without a view selector can omit `observe` in [run_task](bottle_task.py) and register the fixed views `look_up` and `second_view`.

The detector supplies fresh boxes after the view decision. [Bottle geometry](bottle_geometry.py) fits the support on both sides of the base to avoid unreliable depth through transparent plastic. The optical axes point right, down and forward. Rotate them into the stationary task frame with x forward, y left and z up. When the cap is cropped, the measured centre and height refer only to the visible body.

Each lock needs three consecutive measurements with a combined positional spread of at most 18 mm. Planning is followed by a second lock using new frames. A shift over 18 mm discards the plan. The task dispatches at most one sweep and checks the result from the observation pose, then from standing if needed.

## Sweep skills

[The two skills](skills.py) use the standing midline to select the arm. `sweep_side` passes through the visible body. `sweep_high` follows a higher path. The contact point in the demo is 65 mm along the local palm x axis. Adapt the hand geometry to your installation.

The application compiles the return to standing, lift, approach, alignment, sweep and withdrawal into 50 Hz blocks. Each row includes 29 named joint angles and a three-component root rotation vector relative to the session heading, all in radians. The controller owns joint ordering, timing and hand posture. The example uses the first feasible skill unless a predictor is supplied.

## World Model Planning

Pass a [WorldModel](bottle_task.py) callable as `predictor` to `run_bottle`. When both skills are feasible, the task supplies copies of the initial lock and candidate blocks. Use the measured frame IDs to retrieve synchronized images and state from your application.

```python
def predictor(*, observation, candidates, hz):
    history = [m.frame for m in observation.observations]
    return {
        name: model.score(history, candidate.references, candidate.names, hz=hz)
        for name, candidate in candidates.items()
    }
```

The application loads `model`. Return one finite score per candidate, higher is better. An empty mapping keeps the original order. Ties favour the earlier skill. Measured observations determine the outcome.

## License

The source code follows the repository's [Apache 2.0 license](../LICENSE). Robot drivers, controller weights and model credentials are supplied by the application.
