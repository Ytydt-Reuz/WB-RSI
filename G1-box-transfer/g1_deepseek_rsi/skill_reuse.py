"""Compact outcome-grounded context and public-state skill initiation contracts."""
import ast
from copy import deepcopy
import json
from math import dist, isfinite
from pathlib import Path

from .contracts import memory_before

REVISION = 'verified_macro_reuse_v1'
FEEDBACK = {
    'ok', 'error', 'physics_time_s', 'step_verified', 'stable_stop_verified',
    'actual_forward_m', 'actual_lateral_m', 'preparation_verified',
    'bilateral_hug_contact_verified', 'preload_completed', 'loaded_lift_verified',
    'upright_carry_verified', 'placement_stance_ready', 'released_and_settled_verified',
    'current_two_second_grasp_verified', 'current_full_palm_two_second_grasp_verified',
    'grasp_dwell_current_s', 'grasp_dwell_max_s', 'full_palm_grasp_dwell_current_s',
    'full_palm_grasp_dwell_max_s', 'verification', 'visual_contact_evidence',
    'hand_lateral_contact_forces_n',
}


def initiation_matches(initial, current):
    """The same measured pose/stance tolerance applies in planning and execution."""
    try:
        root, joints = current['root_xyz_m'], current['body_q']
        base, reference = initial['root_xyz_m'], initial['body_q']
        return (len(root) == len(base) == 3 and len(joints) == len(reference) == 29
                and all(isfinite(v) for seq in (root, base, joints, reference) for v in seq)
                and current['prepared'] == initial['prepared']
                and current['hugged'] == initial['hugged']
                and (not initial.get('both_feet_loaded', False) or current.get('both_feet_loaded') is True)
                and dist(root, base) <= .12
                and max(abs(a - b) for a, b in zip(joints, reference, strict=True)) <= .35)
    except (KeyError, TypeError, ValueError):
        return False


def target_matches(skill, packet):
    """Compare observed surfaces only, never simulator object coordinates."""
    baseline = skill.get('initiation_target')
    if not baseline or not baseline.get('visible'):
        return True
    current = packet.get('target_measurement', {})
    try:
        point, reference = current['surface_position'], baseline['surface_position']
        return (current.get('visible') is True and len(point) == len(reference) == 3
                and all(isfinite(v) for v in point + reference) and dist(point, reference) <= .12)
    except (KeyError, TypeError, ValueError):
        return False


def compact_record(record):
    """Keep indexed action parameters and verifier evidence, omit nested debug/code."""
    keys = ('episode', 'outcome', 'failure_reason', 'stop_reason', 'physics_s',
            'verification', 'source_context', 'source_episode', 'source_run',
            'hypothesis', 'concrete_change', 'max_verified_grip_dwell_s')
    row = {k: deepcopy(record[k]) for k in keys if k in record}
    row['actions'] = [{'index': i, 'name': a['name'], 'parameters': deepcopy(a['parameters']),
                       'result': {k: deepcopy(v) for k, v in a['result'].items() if k in FEEDBACK}}
                      for i, a in enumerate(record.get('actions', []))]
    row['public_observation_history'] = [{
        'time_s': p.get('time_s'), 'target_measurement': deepcopy(p.get('target_measurement', {})),
        'robot_root_xyz_m': deepcopy(p.get('robot_fk', {}).get('ground_support', {}).get('root_xyz_m')),
        'hand_lateral_contact_forces_n': deepcopy(p.get('robot_fk', {}).get('hand_lateral_contact_forces_n')),
    } for p in record.get('public_observations', [])[-2:]]
    return row


def compact_evidence(records, *, before_episode):
    rows = [r for r in memory_before(records, before_episode) if r.get('status') == 'completed']
    selected = {r['episode']: r for r in rows[-2:]}
    for outcome in ('failure', 'success'):
        row = next((r for r in reversed(rows) if r.get('outcome') == outcome), None)
        if row is not None:
            selected[row['episode']] = row
    return [compact_record(selected[n]) for n in sorted(selected)]


def generation_context(packet, prior, library, limits, api, *, max_actions, physics_s, before_episode):
    support = packet.get('robot_fk', {}).get('ground_support', {})
    state = {'root_xyz_m': support.get('root_xyz_m'),
             'body_q': packet.get('proprioception', {}).get('joint_q'),
             'both_feet_loaded': support.get('both_feet_loaded'), 'prepared': False, 'hugged': False}
    skills = [s for s in library['skills'].values() if s.get('verified')]
    skills.sort(key=lambda s: ({'full_task': 0, 'approach': 1, 'grasp': 2}[s['level']],
                               -len(s['program']), s['skill_id']))
    catalog, applicable = [], []
    for skill in skills:
        matches = (initiation_matches(skill['initiation'], state)
                   and packet.get('target_measurement', {}).get('visible') is True
                   and target_matches(skill, packet))
        if matches:
            applicable.append(skill['skill_id'])
        catalog.append({k: deepcopy(skill[k]) for k in
                        ('skill_id', 'name', 'description', 'level', 'initiation', 'completion') if k in skill})
        catalog[-1].update(command_names=[s['name'] for s in skill['program']],
                           primitive_action_count=len(skill['program']),
                           verified_episode_count=len(skill['evidence_episodes']),
                           recent_evidence_episodes=skill['evidence_episodes'][-3:],
                           applicable_now=matches)
    eligible = [r for r in memory_before(prior, before_episode) if r.get('status') == 'completed']
    return {'context_revision': REVISION, 'current_observation': deepcopy(packet),
            'prior_completed_experience': compact_evidence(eligible, before_episode=before_episode),
            'all_past_outcome_summaries': [{k: r.get(k) for k in ('episode', 'outcome', 'failure_reason', 'physics_s')}
                                           for r in eligible],
            'accumulated_memory': deepcopy(library['memory']), 'verified_skills': catalog,
            'skill_reuse': {'applicable_skill_ids': applicable,
                           'preferred_skill_id': applicable[0] if applicable else None,
                           'motion_time_changes_automatically': False},
            'robot_joint_limits_rad': deepcopy(limits), 'robot_tool_api': deepcopy(api),
            'budget': {'max_actions': max_actions, 'max_observations': 32, 'physics_s': physics_s}}


def uses_applicable_macro(source, identities):
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    body = [n for n in function.body if not (isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    if not body or not isinstance(body[0], (ast.Assign, ast.Expr, ast.Return)):
        return False
    call = body[0].value
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 'tools'
            and call.func.attr == 'execute_skill' and any(
                k.arg == 'skill_id' and isinstance(k.value, ast.Constant) and k.value.value in identities
                for k in call.keywords))


def stage_verified(name, result, *, carrying=False):
    if not result.get('ok') or any(result.get('verification', {}).get(k)
                                  for k in ('fall', 'invalid_physics', 'posture_violation')):
        return False
    key = {'forward_step': 'step_verified', 'prepare_box_hug': 'preparation_verified',
           'hug_box': 'bilateral_hug_contact_verified', 'tighten_box_grip': 'preload_completed',
           'body_motion': 'loaded_lift_verified', 'upright_carry': 'upright_carry_verified',
           'place_box_on_table': 'released_and_settled_verified'}.get(name)
    if key and result.get(key) is not True:
        return False
    if name in ('body_motion', 'upright_carry') or (name == 'forward_step' and carrying):
        return result.get('current_full_palm_two_second_grasp_verified') is True
    return True


def generation_metrics(directory, *, round_attempts=False):
    pattern = 'attempt_*/generation/proposal_*/usage.json' if round_attempts else 'proposal_*/usage.json'
    usage = [json.loads(p.read_text()) for p in Path(directory).glob(pattern)]
    return {'generation_calls': len(usage),
            'generation_prompt_tokens': sum(u.get('prompt_tokens', 0) for u in usage),
            'generation_completion_tokens': sum(u.get('completion_tokens', 0) for u in usage),
            'generation_latency_s': sum(u.get('latency_s', 0.) for u in usage)}
