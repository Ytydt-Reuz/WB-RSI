"""G1 hand sweeps planned from live RGB-D or a recent multi-frame lock.

Planning uses public observe() packets and named robot joints. No
object pose, simulator segmentation, layout target coordinate or outcome enters
the planner. The development runner records evaluator outcomes separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback

import cv2
import mujoco
import numpy as np

from .reference import RobotReference, interpolate_reference
from .scene import CAMERA_MOUNT
from .sonic import DEFAULT_Q, JOINT_NAMES, SonicPolicy, reorder_joints

NOMINAL_RADIUS_M = .0325
NOMINAL_HEIGHT_M = .20
ACTIONS = ('sweep_forward', 'sweep_side', 'sweep_high')


def measured_bottle_center(target, camera):
    """Approximate the cylinder center from its visible surface and shape prior."""
    if not target.get('visible'):
        raise ValueError('A currently visible bottle is required')
    if target.get('source') != 'current_rgb_depth':
        raise ValueError('Bottle localization must come from current RGB-D')
    point = np.asarray(target.get('surface_position'), dtype=float)
    bounds = np.asarray(target.get('surface_bounds'), dtype=float)
    camera_position = np.asarray(camera.get('position'), dtype=float)
    if (point.shape != (3,) or bounds.shape != (2, 3) or camera_position.shape != (3,)
            or not np.isfinite(np.r_[point, bounds.ravel(), camera_position]).all()
            or target.get('pixel_count', 0) < 64):
        raise ValueError('Valid RGB-D surface position and bounds are required')
    ray_xy = point[:2]-camera_position[:2]
    length = np.linalg.norm(ray_xy)
    if length < .05:
        raise ValueError('RGB-D surface is too close to the camera')
    center = point.copy()
    center[:2] += NOMINAL_RADIUS_M * ray_xy/length
    center[2] = float(np.mean(bounds[:, 2]))
    return center


def _robot_from_public_observation(observation):
    prop = observation['proprioception']
    planner = RobotReference()
    measured_q = reorder_joints(prop['joint_q'], prop['joint_names'], planner.joint_names)
    orientation = np.asarray(prop['root_quat_wxyz'], dtype=float)
    if orientation.shape != (4,) or not np.isfinite(orientation).all() or np.linalg.norm(orientation) < 1e-8:
        raise ValueError('Finite measured robot root orientation is required')
    orientation /= np.linalg.norm(orientation)
    root = np.r_[np.zeros(3), orientation]
    planner.set_measured(root, measured_q)
    torso_id = planner.model.body('torso_link').id
    torso_rotation = planner.data.xmat[torso_id].reshape(3, 3)
    projected_camera = planner.data.xpos[torso_id] + torso_rotation @ np.asarray(CAMERA_MOUNT)
    # Camera position is public calibrated robot-camera state, not object truth.
    root[:3] = np.asarray(observation['camera']['position'])-projected_camera
    planner.set_measured(root, measured_q)
    planner.feet = planner.foot_positions()
    planner.foot_rotations = {
        side: planner.data.site_xmat[planner.model.site(f'{side}_sole').id].reshape(3, 3).copy()
        for side in ('left', 'right')}
    planner.com_xy = planner.data.subtree_com[planner.model.body('pelvis').id, :2].copy()
    return planner, root, measured_q


def reference_path_diagnostics(references, joint_names, *, planner=None):
    """Check every proposed robot-only reference, including interpolated interiors.

    Global root placement cancels from robot self-distances. No achieved future
    state or task object is present in this forward-kinematic model.
    """
    values = np.asarray(references)
    if values.ndim != 2 or values.shape[1] != 29 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite (T,29) reference path')
    planner = RobotReference() if planner is None else planner
    worst, worst_tick, violations = 0., None, []
    root_pose = planner.stand[:7].copy()
    for tick, reference in enumerate(values):
        q = reorder_joints(reference, joint_names, planner.joint_names)
        planner.set_measured(root_pose, q)
        report = planner.pose_diagnostics()
        penetration = report['maximum_self_penetration_m']
        if penetration > worst:
            worst, worst_tick = penetration, tick
        if not report['collision_free']:
            violations.append({'reference_tick': tick, **report})
    return {'collision_free': not violations, 'maximum_self_penetration_m': worst,
            'worst_reference_tick': worst_tick, 'checked_reference_ticks': len(values),
            'violations': violations}


def plan_sweep(episode, action_id, measurement, *, metadata=None, lock=None):
    """Return 50 Hz (T,29) references in episode.body_joint_names order.

    measurement is the complete current episode.observe() packet. metadata, if
    supplied, receives planning provenance and stage/IK diagnostics. The episode
    argument is only queried for the public body_joint_names schema.
    """
    if action_id not in ACTIONS:
        raise ValueError('Unknown G1 bottle sweep action')
    target = measurement.get('target_measurement', {})
    center = (measured_bottle_center(target, measurement['camera']) if lock is None
              else lock.center_at(measurement['time_s']))
    source = 'current_rgb_depth' if lock is None else 'locked_rgb_depth'
    planner, root, measured_q = _robot_from_public_observation(measurement)
    side = 'right' if center[1] <= root[1] else 'left'
    strike = center.copy()
    if action_id == 'sweep_high':
        strike[2] += .28 * NOMINAL_HEIGHT_M
    direction = np.array([1., 0., 0.])
    if action_id == 'sweep_side':
        direction = np.array([0., 1. if side == 'right' else -1., 0.])
        strike[0] -= .025
    before, after = strike-.15*direction, strike+.12*direction
    stages = [('approach', before+[0., 0., .08], 1.2),
              ('align', before, .8)]
    rotation = np.eye(3)
    if lock is not None:
        # Approach the elevated bottle from outside the support footprint.
        sign = -1. if side == 'right' else 1.
        strike = center + [-.045, 0., .025 if action_id == 'sweep_high' else -.01]
        before, after = strike-.13*direction, strike+.065*direction
        stages = [('approach', [.22, sign*.33, 1.28], 1.4), ('align', before, .9)]
        pitch = -.55
        c, s = np.cos(pitch), np.sin(pitch)
        rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    stages += [(f'strike_{i}', before+(after-before)*i/4, .14) for i in range(1, 5)]
    chunks, ik, stage_rows = [], [], []
    previous = measured_q.copy()
    offset = 0
    for label, point, duration in stages:
        result = planner.solve(palms={side: point}, palm_rotations={side: rotation},
                               pelvis_height=root[2], avoid_self_collisions=lock is not None)
        record = {'stage': label, 'palm_target': np.asarray(point).tolist(),
                  'position_error_m': result['position_error_m'],
                  'foot_error_m': result['foot_error_m'], 'feasible': result['feasible'],
                  'collision_free': result['collision_free'],
                  'maximum_self_penetration_m': result['maximum_self_penetration_m']}
        ik.append(record)
        if not result['feasible']:
            if metadata is not None:
                metadata.update(source=source, center_estimate=center.tolist(), ik=ik)
            raise ValueError(f'Robot-only IK rejected {label}: palm error {result["position_error_m"]:.4f}m')
        path = interpolate_reference(previous, result['joint_q'], duration, max_speed=1.5)
        chunks.append(path)
        stage_rows.append({'stage': label, 'start_tick': offset, 'ticks': len(path)})
        offset += len(path)
        previous = result['joint_q']
    # Retrace the proposed approach/strike rather than inventing a raised,
    # cross-body endpoint. These are issued references, never achieved futures.
    outward = np.concatenate(chunks)
    withdrawal = outward[::-1].copy()
    chunks.append(withdrawal)
    stage_rows.append({'stage': 'withdraw', 'start_tick': offset, 'ticks': len(withdrawal),
                       'policy': 'reverse_previously_planned_reference_path'})
    offset += len(withdrawal)
    previous = withdrawal[-1]
    nominal = reorder_joints(DEFAULT_Q, JOINT_NAMES, planner.joint_names)
    path = interpolate_reference(previous, nominal, 1.2, max_speed=1.5)
    chunks.append(path)
    stage_rows.append({'stage': 'return_stand', 'start_tick': offset, 'ticks': len(path)})
    result = np.concatenate(chunks)
    result = result[:, [planner.joint_names.index(n) for n in episode.body_joint_names]]
    diagnostic = reference_path_diagnostics(result, episode.body_joint_names, planner=planner)
    if metadata is not None:
        metadata.update(source=source,
                        action_id=action_id, arm=side,
                        center_estimate=center.tolist(), measured_root_pose=root.tolist(),
                        nominal_radius_m=NOMINAL_RADIUS_M, nominal_height_m=NOMINAL_HEIGHT_M,
                        assumptions=['cylinder radius and height nominal priors; not measured true object dimensions',
                                     f'robot camera extrinsic from scene.CAMERA_MOUNT={CAMERA_MOUNT}',
                                     'visible surface median displaced by nominal radius away from camera',
                                     'height from visible bounds' if lock is None else
                                     'height from locked top surface and nominal half-height'],
                        ik=ik, stages=stage_rows, path_diagnostics=diagnostic, reference_hz=50.,
                        joint_names=list(episode.body_joint_names))
    if not diagnostic['collision_free']:
        raise ValueError('Robot-only interpolated sweep path rejected: maximum self-penetration '
                         f'{diagnostic["maximum_self_penetration_m"]:.4f}m')
    return result


def _json(path, value):
    def plain(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, default=plain)+'\n')


def run_development(output, action_id, *, asset_dir=None):
    """Run one retained development attempt; this is not a formal method trial."""
    from .scene import G1Episode, development_layout
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frames = output/'overview_frames'
    frames.mkdir()
    started = time.perf_counter()
    source_paths = [Path(__file__), Path(__file__).with_name('reference.py'),
                    Path(__file__).with_name('scene.py'), Path(__file__).with_name('sonic.py')]
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    _json(output/'manifest.json', {'scope': 'single native G1 bottle development attempt',
          'action_id': action_id, 'source_sha256': source_hashes, 'formal': False})
    policy = SonicPolicy(asset_dir or Path(__file__).resolve().parents[1]/'assets/sonic_table4')
    tracking, metadata, frame_index = [], {}, 0
    status, error = 'not_started', None
    with G1Episode(development_layout('bottle'), limit_s=40.) as episode:
        episode.connect_sonic(policy)
        stand = reorder_joints(DEFAULT_Q, JOINT_NAMES, episode.body_joint_names)

        def frame():
            nonlocal frame_index
            cv2.imwrite(str(frames/f'frame_{frame_index:05d}.png'),
                        cv2.cvtColor(episode.render('overview'), cv2.COLOR_RGB2BGR))
            frame_index += 1

        try:
            frame()
            for tick in range(100):
                episode.policy_tick(stand)
                if tick % 10 == 0:
                    frame()
                if episode.done:
                    break
            observation = episode.observe()
            cv2.imwrite(str(output/'before_rgb.png'), cv2.cvtColor(observation['rgb'], cv2.COLOR_RGB2BGR))
            np.save(output/'before_depth_m.npy', observation['depth'])
            _json(output/'observation.json', {k: v for k, v in observation.items() if k not in ('rgb', 'depth')})
            references = plan_sweep(episode, action_id, observation, metadata=metadata)
            _json(output/'plan.json', metadata)
            np.save(output/'issued_reference_plan.npy', references)
            for tick, reference in enumerate(references):
                target = episode.policy_tick(reference)
                if tick % 5 == 0:
                    tracking.append({'tick': tick, 'time_s': float(episode.data.time),
                                     'reference': reference.tolist(), 'controller_target': target.tolist(),
                                     'measured_q': episode.body_q.tolist(),
                                     'rms_reference_error_rad': float(np.sqrt(np.mean((reference-episode.body_q)**2)))})
                if tick % 10 == 0:
                    frame()
                if episode.done:
                    break
            if not episode.done:
                for tick in range(150):
                    episode.policy_tick(stand)
                    if tick % 10 == 0:
                        frame()
                    if episode.done:
                        break
            status = 'completed'
        except Exception:
            error = traceback.format_exc()
            status = 'development_error'
            _json(output/'plan_error.json', metadata)
        result = episode.result()
        _json(output/'physics.json', result)
        _json(output/'tracking.json', tracking)
        frame()
        summary = {'status': status, 'task_success': result['task_success'], 'fall': result['fall'],
                   'invalid': result['invalid'], 'sim_time_s': result['sim_time_s'],
                   'actual_encoder_calls': policy.encoder_calls, 'actual_decoder_calls': policy.decoder_calls,
                   'error': error, 'wall_s': time.perf_counter()-started, 'formal': False}
        _json(output/'summary.json', summary)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '5', '-i',
                    str(frames/'frame_%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    str(output/'overview.mp4')], check=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--action', choices=ACTIONS, default='sweep_high')
    parser.add_argument('--asset-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(run_development(args.output, args.action, asset_dir=args.asset_dir)), flush=True)
