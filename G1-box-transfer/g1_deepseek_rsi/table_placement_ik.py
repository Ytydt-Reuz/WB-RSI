"""Robot-only planning for a held-box table approach, with fixed entry hand frames."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def site_rotation(robot, name):
    return robot.data.site_xmat[robot.model.site(name).id].reshape(3, 3).copy()


@dataclass
class PlacementEntry:
    feet: dict
    sole_frames: dict
    palm_frames: dict
    palm_offsets: dict
    com_xy: np.ndarray
    root_z: float
    waist_pitch: float


def capture_entry(robot):
    palms = robot.palm_positions()
    midpoint = np.mean(list(palms.values()), axis=0)
    return PlacementEntry(
        feet=robot.foot_positions(),
        sole_frames={s: site_rotation(robot, s + '_sole') for s in palms},
        palm_frames={s: site_rotation(robot, s + '_palm_center') for s in palms},
        palm_offsets={s: p - midpoint for s, p in palms.items()},
        com_xy=robot.data.subtree_com[robot.model.body('pelvis').id, :2].copy(),
        root_z=float(robot.data.qpos[2]),
        waist_pitch=float(robot.data.qpos[robot.model.joint('waist_pitch_joint').qposadr[0]]),
    )


def solve_placement(robot, entry, delta, drop_m, *, hold_entry=False, strong=False, midpoint_xy=None, refine_center=False, horizontal_span=(.215, .350)):
    """Return robot.solve result. delta is common wrist translation, or separate release targets.

    Copy entry once upon arriving at the table; each call starts from current robot FK.
    A side-specific release delta uses the separation of the current hands after unloading.
    """
    actual = robot.palm_positions()
    midpoint = np.mean(list(actual.values()), axis=0)
    if isinstance(delta, dict):
        targets = {side: actual[side] + np.asarray(delta[side]) for side in actual}
    else:
        goal_mid = midpoint + np.asarray(delta)
        if midpoint_xy is not None:
            goal_mid[:2] = np.asarray(midpoint_xy)
        targets = {side: goal_mid + off for side, off in entry.palm_offsets.items()}
    sole_mid = np.mean(list(entry.feet.values()), axis=0)
    reach = np.mean(list(targets.values()), axis=0)[0] - sole_mid[0]
    t = np.clip((reach - horizontal_span[0]) / (horizontal_span[1] - horizontal_span[0]), 0., 1.)
    t = t*t*(3.-2.*t)
    u = np.clip(drop_m / .068, 0., 1.)
    final_z = .750 - .100*u
    final_w = (-.350 if strong else -.340) - .050*u
    robot.feet = {s: p.copy() for s, p in entry.feet.items()}
    robot.foot_rotations = {s: mat.copy() for s, mat in entry.sole_frames.items()}
    robot.com_xy = sole_mid[:2] + [.063*t, 0.]
    waist = (1.-t)*.015 + t*final_w
    height = final_z
    if hold_entry:
        robot.com_xy += (1.-t)*(entry.com_xy - sole_mid[:2])
        waist += (1.-t)*(entry.waist_pitch - .015)
        height = (1.-t)*entry.root_z + t*final_z

    desired = {s: p.copy() for s, p in targets.items()}
    frames = {s: mat.copy() for s, mat in entry.palm_frames.items()}
    nominal = robot.nominal.copy()
    try:
        robot.nominal = robot.data.qpos[robot.qadr].copy()
        for attempt in range(3):
            result = robot.solve(
                palms=desired, palm_rotations=frames, pelvis_height=height,
                waist_pitch=waist, waist_weight=12., com_weight=140. if strong else 115.,
                task_weights=dict(foot_translation=200. if strong else 110., foot_rotation=10., palm_translation=320. if strong else 260.,
                                  palm_rotation=30. if strong else 25., pelvis_z=1.8 if strong else 1.5, pelvis_rotation=4.),
                iterations=240, avoid_self_collisions=True,
            )
            if attempt == 2:
                break
            pose = robot.palm_positions()
            residual = (targets['left'] - targets['right']) - (pose['left'] - pose['right'])
            correction = .5*np.clip(residual, -.007, .007)
            common = .5*(targets['left']+targets['right']-pose['left']-pose['right']) if refine_center else np.zeros(3)
            common = np.clip(common, -.008, .008)
            desired['left'] += correction + common
            desired['right'] += common - correction
            for side, frame in entry.palm_frames.items():
                err = Rotation.from_matrix(frame @ site_rotation(robot, side+'_palm_center').T).as_rotvec()
                frames[side] = Rotation.from_rotvec(np.clip(err, -.025, .025)).as_matrix() @ frames[side]
    finally:
        robot.nominal = nominal
    result['absolute_target_error_m'] = max(np.linalg.norm(result['palms'][s]-targets[s]) for s in targets)
    result['palm_span_error_m'] = np.linalg.norm(
        result['palms']['left']-result['palms']['right']-(targets['left']-targets['right']))
    result['target_com_xy'] = robot.com_xy.copy()
    return result
