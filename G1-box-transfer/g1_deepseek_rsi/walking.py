"""Object-independent SONIC forward gait and measured footfall verification."""
import numpy as np

from g1_controller_diagnostics.planner import build_inputs, valid_frames

STEP_VERSION = 'sonic_forward_step_v1'
STEP_SPEED_MPS = .30
STEP_WALK_S = 1.20
STEP_SETTLE_S = 2.
STOP_WINDOW_S = .5


def compile_forward_step(planner, actual_context, heading_rad):
    """Compile a short continuous gait followed by native idle, not a frozen walking frame.

    Subsequent contexts contain known proposed poses, as in native motion playback.
    Predicted root XYZ is retained for auditing; the executor never writes it to physics.
    """
    direction = np.array([np.cos(heading_rad), np.sin(heading_rad), 0.], np.float32)

    def predict(context, mode):
        inputs = build_inputs(context, mode=mode, height=-1., seed=0)
        inputs['target_vel'][:] = STEP_SPEED_MPS if mode == 1 else -1.
        inputs['movement_direction'][0] = direction if mode == 1 else np.zeros(3)
        inputs['facing_direction'][0] = direction
        raw = dict(zip((o['name'] for o in planner.outputs), planner.session.run(None, inputs)))
        return valid_frames(raw['mujoco_qpos'], raw['num_pred_frames'])

    target = round(STEP_WALK_S * 30) + 1
    motion = predict(actual_context, 1)
    while len(motion) < target + 4:
        continuation = predict(motion[-4:], 1)
        if len(continuation) <= 4:
            raise ValueError('Native walking continuation has no future frames')
        motion = np.concatenate([motion, continuation[4:]])
    motion = motion[:target]
    stop = predict(motion[-4:], 0)
    if len(stop) <= 4:
        raise ValueError('Native stop has no future frames')
    return np.concatenate([motion, stop[4:]])


def measured_stable_stop(trace):
    """Measure a stopped, feet-only stance over the final half-second."""
    if not trace:
        return {'stable_stop_verified': False, 'last_0_5s_root_speed_max_mps': 0.}
    tail = [r for r in trace if r['time_s'] > trace[-1]['time_s'] - STOP_WINDOW_S - 1e-8]
    times = np.array([r['time_s'] for r in tail])
    positions = np.array([r['root_xyz_m'][:2] for r in tail])
    max_speed = (float((np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)).max())
                 if len(tail) > 1 else 0.)
    stable = (len(tail) >= 249 and max_speed < .04 and
              all(r['both_feet_loaded'] and r['heels_and_toes_down'] and
                  r['nonfoot_floor_normal_n'] <= 1. for r in tail))
    return {'stable_stop_verified': bool(stable), 'last_0_5s_root_speed_max_mps': max_speed}


def measured_step_outcome(trace, heading_rad, verification,*,minimum_forward_m=.15):
    """Require actual swing/landing and stopped double support, not just base motion."""
    forward = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    lateral = np.array([-forward[1], forward[0]])
    root = np.array([r['root_xyz_m'] for r in trace])
    delta = root[-1, :2] - root[0, :2]
    events = []
    for side in ('left', 'right'):
        air_start = None
        last_ground = np.asarray(trace[0]['feet'][side]['sole_xyz_m'])[:2]
        for row in trace:
            foot = row['feet'][side]
            xyz, force = np.asarray(foot['sole_xyz_m']), foot['normal_force_n']
            if xyz[2] > .015 and force < 5.:
                if air_start is None:
                    air_start = row['time_s']
            elif force > 20. and xyz[2] < .015:
                advance = float((xyz[:2] - last_ground) @ forward)
                if air_start is not None and row['time_s'] - air_start >= .04 and advance >= .05:
                    events.append({'side': side, 'time_s': row['time_s'],
                                   'air_s': row['time_s'] - air_start, 'forward_m': advance})
                air_start = None
                last_ground = xyz[:2]
    stop = measured_stable_stop(trace)
    fwd, side_m = float(delta @ forward), float(delta @ lateral)
    physical_ok = not any(verification[k] for k in ('fall', 'invalid_physics', 'posture_violation'))
    verified = (fwd >= minimum_forward_m and abs(side_m) <= .08 and stop['stable_stop_verified'] and physical_ok and
                {r['side'] for r in events} == {'left', 'right'})
    return {'step_verified': verified, 'actual_forward_m': fwd, 'actual_lateral_m': side_m,
            'forward_landing_events': sorted(events, key=lambda r: r['time_s']),
            'foot_peak_lift_m': {s: float(max(r['feet'][s]['sole_xyz_m'][2] for r in trace) -
                                          trace[0]['feet'][s]['sole_xyz_m'][2])
                                 for s in ('left', 'right')},
            **stop,
            'max_nonfoot_floor_force_n': max(r['nonfoot_floor_normal_n'] for r in trace)}
