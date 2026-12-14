"""Outcome-grounded local skills, causal retrieval and restartable round records."""
from copy import deepcopy
import csv
import hashlib
import json
from math import dist
from pathlib import Path

from .code_policy import compact_experience
from .contracts import validate_action,verified_requested_task


def completed_records(root):
    records = [json.loads(p.read_text()) for p in sorted((Path(root) / 'rounds').glob('round_*/result.json'))]
    records = [r for r in records if r.get('status') == 'completed']
    if [r['episode'] for r in records] != list(range(1, len(records) + 1)):
        raise ValueError('Completed round checkpoints must be contiguous from round 1')
    return records


def next_round(records, rounds):
    valid = [r for r in records if r.get('status') == 'completed' and r['episode'] > 0]
    return len(valid) + 1 if len(valid) < rounds else None


def _operator_execution(metadata):
    return (any(metadata.get(key) is True for key in (
                'operator_check', 'operator_calibration_only', 'operator_warm_start_only'))
            or any(metadata.get(key) is False for key in (
                'counts_as_rsi_attempt', 'counts_as_agent_or_rsi_attempt', 'full_from_initial_scene_validation')))


def _completed_trial(record):
    runtime_error = (record.get('execution_report') or {}).get('runtime_error')
    return (record.get('status') == 'completed' and record.get('split') == 'exploration'
            and not _operator_execution(record) and not _operator_execution(record.get('source_context') or {})
            and not any('operator requested stop' in (reason or '').lower()
                        for reason in (record.get('stop_reason'), runtime_error)))


def _attempt_path(source_run, record):
    round_dir = source_run / 'rounds' / f"round_{record['episode']:03d}"
    original = record.get('attempt_directory')
    if not original:
        return round_dir
    original = Path(original)
    archived = round_dir / original.name
    return original if not archived.exists() and original.is_absolute() and original.exists() else archived


def _checked_segment(actions, start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(actions):
        return []
    segment = actions[start:end]
    if any(not a['result'].get('ok') or a['name'] in ('observe', 'finish', 'execute_skill') for a in segment):
        return []
    if any(a['result'].get('verification', {}).get(key) for a in segment
           for key in ('fall', 'invalid_physics', 'posture_violation')):
        return []
    return segment


def _verified_approach(segment):
    if not segment or any(a['name'] not in ('forward_step', 'hold') for a in segment):
        return False
    steps = [a['result'] for a in segment if a['name'] == 'forward_step']
    if not steps or not all(result.get('step_verified') for result in steps):
        return False
    for action in segment:
        before = action['robot_before']
        if before.get('prepared') is not False or before.get('hugged') is not False:
            return False
    first = segment[0]['robot_before']
    last = segment[-1]
    stable_stop = last['result'].get('stable_stop_verified')
    return (first.get('both_feet_loaded', True) and 'root_xyz_m' in first and 'body_q' in first
            and stable_stop is True)


def _segment_program(segment):
    program = [{'name': action['name'], 'parameters': deepcopy(action['parameters'])} for action in segment]
    for step in program:
        validate_action(step['name'], step['parameters'])
    return program


def _matching_initiation(initial, measured):
    # Use the same position and joint tolerances as EvolvingTools skill execution.
    return (dist(initial['root_xyz_m'], measured['root_xyz_m']) <= .12
            and max(abs(a - b) for a, b in zip(initial['body_q'], measured['body_q'], strict=True)) <= .35)


def _transfer_approach(skill, records, mapping):
    if not skill.get('verified') or skill.get('level') != 'approach':
        return None
    evidence = {}
    for source in skill['source_segments']:
        episode = source['episode']
        if episode in evidence or episode not in records or episode not in skill['evidence_episodes']:
            continue
        segment = _checked_segment(records[episode].get('actions', []), source['start_action'], source['end_action'])
        if _verified_approach(segment) and _segment_program(segment) == skill['program']:
            evidence[episode] = (source, segment[0]['robot_before'])
    if not evidence:
        return None
    initial = evidence[min(evidence)][1]
    episodes = [n for n in sorted(evidence) if _matching_initiation(initial, evidence[n][1])]
    if len(episodes) < 2:
        return None
    return {**skill, 'evidence_episodes': [mapping[n] for n in episodes],
            'source_segments': [{**evidence[n][0], 'source_episode': n, 'episode': mapping[n]} for n in episodes],
            'initiation': deepcopy(initial),
            'transfer_scope': 'Historical unloaded approach with measured footfalls'}


def _historical_lessons(source_run, records, provenance):
    for episode in reversed(records):
        path = source_run / 'rounds' / f'round_{episode:03d}' / 'consolidation.json'
        if path.is_file():
            review = json.loads(path.read_text())
            return {'lessons': review.get('lessons', []), 'next_hypothesis': review.get('next_hypothesis', ''),
                    'source_context': {**provenance, 'source_run': str(source_run), 'source_episode': episode}}
    return {'lessons': [], 'next_hypothesis': ''}


def load_prior_run(source_run):
    source_run = Path(source_run)
    protocol = json.loads((source_run / 'protocol.json').read_text())
    material = protocol.get('layout_before_reset', {}).get('friction')
    provenance = {'friction': material, 'protocol_schema': protocol.get('schema'),
                  'control_source_run': str(source_run),
                  **{key: value for key, value in protocol.items() if key.endswith(('_version', '_primitive'))}}
    records = {}
    if not _operator_execution(protocol) and not (source_run / 'warm_start_lineage.json').exists():
        for row in completed_records(source_run):
            attempt = _attempt_path(source_run, row)
            if _completed_trial(row) and not any((directory / 'warm_start_lineage.json').exists()
                                                 for directory in (attempt, attempt / 'execution')):
                records[row['episode']] = row
    mapping = {original: index - len(records) + 1 for index, original in enumerate(records)}
    imported = []
    for original, record in records.items():
        row = deepcopy(record)
        row.update(episode=mapping[original], source_episode=original, source_run=str(source_run),
                   source_context={**provenance, **(row.get('source_context') or {})})
        if 'max_verified_grip_dwell_s' not in row:
            path = _attempt_path(source_run, record) / 'execution/physics_evaluator_only.json'
            evaluation = json.loads(path.read_text()) if path.is_file() else {}
            row['max_verified_grip_dwell_s'] = evaluation.get('max_verified_grip_dwell_s', 0.)
        imported.append(row)
    registry = {}
    if len(records) >= 2:
        for path in sorted((source_run / 'skills').glob('*.json')):
            try:
                skill = _transfer_approach(json.loads(path.read_text()), records, mapping)
                if skill is not None:
                    registry[skill['skill_id']] = skill
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
    memory = _historical_lessons(source_run, records, provenance)
    return {'records': imported, 'registry': registry, 'memory': memory, 'source_friction': material}


def context_records(records, *, before_episode):
    prior = compact_experience(records, before_episode=before_episode)
    selected = prior[-4:]
    by_episode = {r['episode']: r for r in records}
    ranked = sorted(prior, key=lambda r: (
                    bool(r.get('verification', {}).get('task_complete_verified')),
                    bool(r.get('verification', {}).get('grasp_held_2s_verified')),
                    by_episode[r['episode']].get('max_verified_grip_dwell_s', 0.),
                    bool(r.get('verification', {}).get('lift_8cm_observed')),
                    bool(r.get('verification', {}).get('bilateral_contact_observed'))),
                    reverse=True)
    for row in ranked[:2]:
        if row['episode'] not in [r['episode'] for r in selected]: selected.append(row)
    selected.sort(key=lambda r: r['episode'])
    for row in selected:
        original = by_episode[row['episode']]
        row['max_verified_grip_dwell_s'] = original.get('max_verified_grip_dwell_s', 0.)
        row['source_context'] = deepcopy(original.get('source_context', {}))
        if 'source_episode' in original: row['source_episode'] = original['source_episode']
        row['public_observation_history'] = deepcopy(original.get('public_observations', [])[-4:])
        row['hypothesis'] = original.get('hypothesis')
        row['concrete_change'] = original.get('concrete_change')
        for action, source in zip(row.get('actions', []), original.get('actions', [])):
            action['result']['current_two_second_grasp_verified'] = source['result'].get('current_two_second_grasp_verified', False)
            for key in ('grasp_dwell_current_s', 'grasp_dwell_max_s', 'preload_completed',
                        'hand_lateral_contact_forces_n', 'visual_contact_evidence',
                        'current_full_palm_two_second_grasp_verified','full_palm_grasp_dwell_current_s',
                        'full_palm_grasp_dwell_max_s'):
                if key in source['result']: action['result'][key] = deepcopy(source['result'][key])
    return selected


def update_skills(registry, record, proposals):
    result = deepcopy(registry)
    if not _completed_trial(record) or record.get('source_run') or record.get('episode', 0) <= 0:
        return result
    actions = record.get('actions', [])
    for proposal in proposals[:6]:
        try:
            start, end = proposal['start_action'], proposal['end_action']
            segment = _checked_segment(actions, start, end)
            if not segment: continue
            last = segment[-1]['result']; verification = last.get('verification', {})
            level = proposal['level']
            if level == 'approach':
                if not _verified_approach(segment): continue
            elif level == 'grasp':
                if not last.get('current_two_second_grasp_verified'): continue
                if last.get('current_full_palm_two_second_grasp_verified') is not True: continue
            elif level == 'full_task':
                if not verified_requested_task(verification) or start != 0: continue
            else: continue
            initial = segment[0]['robot_before']
            if not all(k in initial for k in ('root_xyz_m', 'body_q', 'prepared', 'hugged')): continue
            program = _segment_program(segment)
            digest = hashlib.sha256(json.dumps({'level': level, 'program': program}, sort_keys=True).encode()).hexdigest()[:16]
            identity = 'learned_' + digest
            skill = result.setdefault(identity, {'skill_id': identity, 'name': str(proposal.get('name', identity))[:100],
                'description': str(proposal.get('description', ''))[:600], 'level': level, 'program': program,
                'initiation': deepcopy(initial), 'evidence_episodes': [], 'source_segments': [],
                'verified': False, 'distilled_by': 'deepseek-v4-pro',
                'completion': {'approach': 'measured stable forward footfalls', 'grasp': 'current unsupported full-palm grasp >=2s',
                               'full_task': 'released placement and settled tabletop goal'}[level],
                'failure': 'Any rejected command, incompatible start, fall, or unmet postcondition'})
            if start == 0 and record.get('public_observations') and 'initiation_target' not in skill:
                target = record['public_observations'][0].get('target_measurement', {})
                if target.get('visible') and 'surface_position' in target:
                    skill['initiation_target'] = {k: deepcopy(target[k]) for k in ('visible', 'surface_position')}
            if record['episode'] not in skill['evidence_episodes']:
                skill['evidence_episodes'].append(record['episode'])
                skill['source_segments'].append({'episode': record['episode'], 'start_action': start, 'end_action': end})
            skill['verified'] = len(skill['evidence_episodes']) >= 2
        except (KeyError, TypeError, ValueError):
            continue
    return result


def write_metrics(root, records):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    rows = [r for r in records if r.get('status') == 'completed' and r.get('episode', 0) > 0]
    efficiency = ['agent_revision', 'macro_invocations', 'macros_completed', 'primitive_action_calls',
                  'policy_action_calls', 'generation_calls', 'generation_prompt_tokens',
                  'generation_completion_tokens', 'generation_latency_s']
    names = ['episode', 'task_success', 'bilateral_contact', 'lift_8cm', 'grasp_2s', 'physics_s', 'wall_s', 'memory_records', 'verified_skills', 'max_grip_dwell_s'] + efficiency
    with (root / 'iterations.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names); writer.writeheader()
        for row in rows:
            v = row.get('verification', {})
            writer.writerow({'episode': row['episode'], 'task_success': int(row['outcome'] == 'success'),
                'bilateral_contact': int(v.get('bilateral_contact_observed', False)), 'lift_8cm': int(v.get('lift_8cm_observed', False)),
                'grasp_2s': int(v.get('grasp_held_2s_verified', False)), 'physics_s': row.get('physics_s', 0),
                'wall_s': row.get('wall_s', 0), 'memory_records': row.get('source_memory_version', 0),
                'verified_skills': row.get('verified_skills_at_start', 0),
                'max_grip_dwell_s': row.get('max_verified_grip_dwell_s', 0.),
                **{k: row.get(k, '') for k in efficiency}})
    with (root / 'groups_of_5.csv').open('w', newline='') as f:
        fields = ['group', 'first_round', 'last_round', 'n', 'task_success_rate', 'grasp_2s_rate', 'lift_8cm_rate']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for start in range(0, len(rows), 5):
            group = rows[start:start+5]
            writer.writerow({'group': start // 5 + 1, 'first_round': group[0]['episode'], 'last_round': group[-1]['episode'],
                'n': len(group), 'task_success_rate': sum(r['outcome'] == 'success' for r in group) / len(group),
                'grasp_2s_rate': sum(bool(r.get('verification', {}).get('grasp_held_2s_verified')) for r in group) / len(group),
                'lift_8cm_rate': sum(bool(r.get('verification', {}).get('lift_8cm_observed')) for r in group) / len(group)})
