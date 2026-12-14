"""Preserve bounded histories of previously recorded public robot observations."""
from copy import deepcopy
import json
from pathlib import Path

from .code_policy import compact_experience


def select(value, keys):
    return {k: deepcopy(value[k]) for k in keys if k in value}


def observation_summary(packet):
    """Whitelist measured RGB-D/proprioception; never include evaluator records."""
    result = select(packet, ('time_s', 'physics_step'))
    if 'target_measurement' in packet:
        result['target_measurement'] = select(packet['target_measurement'],
            ('visible', 'source', 'pixel_count', 'bbox', 'surface_position', 'surface_bounds'))
    if 'proprioception' in packet:
        result['proprioception'] = select(packet['proprioception'],
            ('joint_names', 'joint_q', 'joint_dq', 'root_quat_wxyz', 'hand_joint_names', 'hand_q'))
    if 'robot_fk' in packet:
        fk = packet['robot_fk']
        result['robot_fk'] = select(fk, ('root_height_m', 'hand_lateral_contact_forces_n'))
        if 'palms_xyz' in fk:
            result['robot_fk']['palms_xyz'] = select(fk['palms_xyz'], ('left', 'right'))
        if 'ground_support' in fk:
            support = fk['ground_support']
            result['robot_fk']['ground_support'] = select(support,
                ('root_xyz_m', 'root_height_m', 'both_feet_loaded', 'heels_and_toes_down',
                 'nonfoot_floor_normal_n', 'hip_above_knee_m', 'deep_feet_squat_verified'))
            if 'feet' in support:
                feet = {}
                for side in ('left', 'right'):
                    if side in support['feet']:
                        feet[side] = select(support['feet'][side],
                            ('normal_force_n', 'heel_clearance_m', 'toe_clearance_m',
                             'sole_xyz_m', 'sole_tilt_deg'))
                result['robot_fk']['ground_support']['feet'] = feet
    if 'last_issued' in packet:
        issued = packet['last_issued']
        result['last_issued'] = select(issued, ('hand_targets',))
        if 'body_joint_targets' in issued:
            result['last_issued']['body_joint_targets'] = {
                k: deepcopy(v) for k, v in issued['body_joint_targets'].items()
                if k.endswith('_joint') and isinstance(v, (int, float))}
    return result


def prior_with_observations(records, locations, *, before_episode, max_states=8):
    """Only enrich completed past exploration; locations point to public packets."""
    if type(max_states) is not int or not 2 <= max_states <= 64:
        raise ValueError('Use 2..64 public states per completed record')
    prior = compact_experience(records, before_episode=before_episode)
    for row in prior:
        states = [observation_summary(json.loads(Path(p).read_text()))
                  for p in locations.get(row['episode'], [])]
        states.sort(key=lambda p: p.get('time_s', 0.))
        unique, seen = [], set()
        for state in states:
            identity = json.dumps(state, sort_keys=True, allow_nan=False)
            if identity not in seen:
                unique.append(state); seen.add(identity)
        if len(unique) > max_states:
            indices = [round(i * (len(unique)-1) / (max_states-1)) for i in range(max_states)]
            unique = [unique[i] for i in indices]
        row['public_observation_history'] = unique
    return prior
