"""Detached, resumable Flash/Pro WB-RSI evolution with optional World Model Planning forecasts."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from .code_policy import execute_policy
from .code_policy_run import CODE_SYSTEM, FlashObserver
from .client import DeepSeekClient, TOOLS
from .evolution_memory import completed_records, context_records, next_round, update_skills, write_metrics, load_prior_run
from .evolution_tools import EvolvingTools, validate_evolution_policy
from .experience import observation_summary
from .run import save, failure_reason
from .scenario import box_layout
from .skill_reuse import (REVISION, generation_context, compact_record,
                          uses_applicable_macro, generation_metrics)
from .world_model_planning import load_world_model

CODE = Path(__file__).resolve().parents[1]


def progress(root, phase, **extra):
    save(Path(root) / 'status.json', {'status': 'running', 'phase': phase,
                                    'updated_at': time.time(), **extra})


def attempt_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name.rsplit('_', 1)[1]) for p in root.glob('attempt_*') if p.is_dir()), default=0) + 1
    path = root / f'attempt_{number:03d}'; path.mkdir()
    return path


def export_library(root, registry):
    for name in ('skills', 'tools', 'code', 'memory'):
        (root / name).mkdir(exist_ok=True)
    save(root / 'memory/skill_candidates.json', registry)
    for identity, skill in registry.items():
        if not skill['verified']: continue
        save(root / 'skills' / (identity + '.json'), skill)
        # The executable macro body is the checked source segment, never invented parameters.
        (root / 'tools' / (identity + '.py')).write_text(
            '# Adapter for the DeepSeek-distilled, physically verified macro in the skill registry.\n'
            'def policy(tools):\n    return tools.execute_skill(skill_id=' + repr(identity) + ')\n')


def run_rounds(root, *, rounds, seeds, execute, consolidate, sleeper=time.sleep,
               initial_registry=None, initial_memory=None, world_model_enabled=False):
    """Commit physics before consolidation; re-derive memory deterministically on resume."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    control = root / 'CONTROL'
    if not control.exists(): control.write_text('continue\n')
    records = completed_records(root)
    registry = deepcopy(initial_registry or {})
    memory = deepcopy(initial_memory or {'lessons': [], 'next_hypothesis': ''})
    failures = 0
    reviewed = set()

    def retry(phase, exc, directory):
        nonlocal failures
        failures += 1
        delay = min(300., 30. * 2 ** min(failures - 1, 4))
        save(directory / 'error.json', {'status': 'interrupted_infrastructure_or_generation',
            'error': type(exc).__name__ + ': ' + str(exc), 'traceback': traceback.format_exc(),
            'retry_seconds': delay, 'time': time.time()})
        progress(root, phase, completed=len(records), scheduled=rounds, retry_seconds=delay,
                 error=type(exc).__name__ + ': ' + str(exc))
        print('AUTOMATIC_RETRY', phase, type(exc).__name__, 'after', delay, flush=True)
        sleeper(delay)

    while control.read_text().strip() == 'continue':
        # A crash after result.json but before review never repeats that physical execution.
        for record in records:
            number = record['episode']
            if number in reviewed: continue
            directory = root / 'rounds' / f'round_{number:03d}'
            path = directory / 'consolidation.json'
            while not path.exists() and control.read_text().strip() == 'continue':
                attempt = attempt_directory(directory / 'consolidation')
                try:
                    progress(root, 'consolidating', completed=len(records), scheduled=rounds, episode=number)
                    proposal = consolidate(record, attempt, seeds + records[:number-1], memory)
                    save(path, proposal); failures = 0
                except Exception as exc:
                    retry('consolidation_retry', exc, attempt)
            if not path.exists(): break
            proposal = json.loads(path.read_text())
            skill_proposals=proposal.get('skill_proposals', [])
            if not record.get('verification',{}).get('requested_full_sequence_verified',False):
                skill_proposals=[s for s in skill_proposals if s.get('level')!='full_task']
            registry = update_skills(registry, record, skill_proposals)
            memory = {'lessons': proposal.get('lessons', [])[:16],
                      'next_hypothesis': proposal.get('next_hypothesis', ''),
                      'updated_after_round': number}
            reviewed.add(number)
        export_library(root, registry)
        save(root / 'memory/lessons.json', memory)
        save(root / 'memory/experience.json', seeds + records)
        write_metrics(root, records)
        number = next_round(records, rounds)
        if number is None or control.read_text().strip() != 'continue': break
        directory = root / 'rounds' / f'round_{number:03d}'
        attempt = attempt_directory(directory)
        skills = {k: v for k, v in registry.items() if v['verified']}
        prior = seeds + records
        save(attempt / 'memory_at_start.json', {'completed_episodes': [r['episode'] for r in prior],
              'lessons': memory, 'verified_skills': list(skills.values())})
        try:
            progress(root, 'starting_round', completed=len(records), scheduled=rounds, episode=number,
                     verified_skills=len(skills), memory_records=len(prior))
            record = execute(number, attempt, prior, {'skills': skills, 'memory': memory})
            interrupted=any('operator requested stop'in str(reason or '').lower()for reason in
                [record.get('stop_reason'),(record.get('execution_report')or{}).get('runtime_error')])
            if interrupted:
                record['status']='interrupted_operator';record['attempt_directory']=str(attempt)
                save(attempt/'result.json',record)
                control.write_text('stop\n')
                progress(root,'stopped_by_operator',completed=len(records),scheduled=rounds,episode=number)
                break
            if record.get('status') != 'completed' or record.get('episode') != number:
                raise ValueError('Only a closed execution of the current round may be committed')
            record['attempt_directory'] = str(attempt)
            save(attempt / 'result.json', record)
            save(directory / 'result.json', record)
            records.append(record); failures = 0
            if record.get('policy_source'):
                (root / 'code/latest_policy.py').write_text(record['policy_source'])
                if record['outcome'] == 'success':
                    (root / 'code/verified_full_task_policy.py').write_text(record['policy_source'])
            print('ROUND_COMPLETE', json.dumps({k: record.get(k) for k in
                  ('episode', 'outcome', 'failure_reason', 'physics_s', 'verification')}), flush=True)
        except Exception as exc:
            retry('execution_or_generation_retry', exc, attempt)
    summary = {'status': 'completed' if len(records) == rounds and len(reviewed) == rounds else 'stopped',
               'completed': len(records), 'scheduled': rounds, 'consolidated': len(reviewed),
               'verified_skill_ids': [k for k, v in registry.items() if v['verified']],
               'finished_at': time.time(), 'world_model_enabled': world_model_enabled}
    save(root / 'summary.json', summary); save(root / 'status.json', summary)
    return summary


EVOLUTION_SYSTEM = CODE_SYSTEM + '''
You are evolving WB-RSI through outcome-labelled experience.
The controller and scene are frozen: improve only programs, wrist/body/hand commands,
active observations, and verified reusable macros. Select a concrete change addressing
the previous measured failure; do not emit the same failed recipe indefinitely.
The full task requires stable full-palm lifting, upright standing, actual loaded
footfalls toward the table, and verified released tabletop settlement.
Before carrying, require an actual unsupported bilateral grasp held for two seconds;
current_two_second_grasp_verified in tool feedback is a CURRENT predicate, whereas
the standard verification milestones are historical. Do not carry empty-handed.
You may explore bounded hand, waist, joint and palm adjustments and a gradual lift.
Hug while crouched; do not demand an 8cm lift before actually trying to lift.
This control revision uses box sliding friction1.6. Previous experience retains
its material and controller provenance. Dimensions/mass remain .16/.32/.24m and .35kg.
After hug_box, use a fresh Flash/RGB-D observation, then tighten_box_grip to move
the two visibly touching/near palms a little farther inward. Default step_m=.005
PER HAND, steps=2; in palm-force mode this smoothly increases squeeze to about10N
without accumulating an arm position bias. Keep finger_curl<=.02 and thumb_fold=0;
maximum finger curl tilts the palm off the box. The tool checks tactile pressure
and retains original motor/IK limits. Its automatic fresh Flash
check can support uncertain visual contact with actual bilateral tactile contact.
Require preload_completed before standing. A visible touch alone is not a grasp.
Optimize using measured grasp_dwell_current_s / grasp_dwell_max_s as well as the
unchanged 2s predicate, plus current_full_palm_two_second_grasp_verified. Previous
grasp results used earlier control revisions and do not certify this revision.
The new tool seats both palm planes and uses a slow feet-supported body rise.
Do not lower palms
blindly: .24m is the box HEIGHT, not its floor-level bottom. Thumb limit is .724312.
Read preparation_verified from the prepare_box_hug RECEIPT, and contact from the hug_box
RECEIPT. Milestones are in tools.verification() / observation['verification'].
Observe does NOT place tool-specific fields at its top level. Root XYZ is under
observation['robot_fk']['ground_support']['root_xyz_m'].
The default tools are prepared controls, not learned task successes. Macros listed as
verified may be called through tools.execute_skill(skill_id='literal_id'); their
individual commands still count against the action budget and all original guards.
A macro can replace its constituent calls: do not add another preparation/hug after
a macro which already includes them. Exactly one expanded prepare and hug, outside
repeat loops, are required. Otherwise use the explicit tools.
Return JSON {"hypothesis":"...", "concrete_change":"...", "code":"def policy(tools):..."}.
Include a complete guarded path to transport/release/settle and check
task_complete_verified. A failed grip can stop earlier; never claim unverified success.

Reuse policy for this agent revision: skill_reuse.preferred_skill_id identifies a
previously verified macro compatible with the current measured robot and RGB-D
context. If it is present, actually call tools.execute_skill with an applicable
literal skill_id as the first executable policy statement (assign its result if
needed), unconditionally and outside loops. Prefer the full_task
macro when available. Do not rewrite its constituent motions or duplicate its
prepare/hug/stand/walk calls. The stage instructions above apply INSIDE the macro;
the runner enforces stage receipts and all original physical and action budgets.
Its tighten stage automatically obtains fresh Flash/RGB-D contact evidence.
The initial observation in this request is already fresh; do not request an
identical initial frame before calling the macro. A full_task macro returns
skill_completion_verified and verification; verify the actual lift_8cm_observed,
grasp_held_2s_verified and task_complete_verified, then RETURN a factual dictionary.
Do not call finish or observe after terminal success. Aim for at most20 Python
lines when using a full_task macro. If no macro is applicable, use explicit tools
and retain safe termination. Failed macro initiation must stop the attempt, not
trigger an unguarded second execution of the same task. Keep the hypothesis and
concrete_change concise. Optimize policy/decision overhead; fixed macro trajectories
do not automatically become faster physical motions.
'''

REVIEW_SYSTEM = '''Consolidate a completed WB-RSI robot attempt, using ONLY supplied sensor,
action and verifier records. The scene/controller/model weights remain frozen.
Preserve successful local segments even when the whole task failed,
and preserve failures as negative evidence. Do not claim causal improvement from a
single trial or treat contact/brief lift as a verified stable grasp.
Return JSON with: lessons (up to16 short actionable strings, replacing the previous
list while retaining still-relevant findings), next_hypothesis (one concrete program
change to test), skill_proposals (up to6 objects with name,description,level,
start_action,end_action). Indices refer to CURRENT attempt's actual flattened actions:
start inclusive, end exclusive, zero-based. Levels: approach (only stable verified
forward steps/holds), grasp (ends with CURRENT unsupported bilateral grasp >=2s),
full_task (prefix from action0 ending in verified released/settled table success).
The source commands/parameters will be copied exactly and independently checked.
Do not invent a successful segment or new parameters in a skill. Propose the same
successful segment again if confirmed in another independent round; two distinct
verified executions are required before skill promotion. Generated code is provided
for diagnosis but failed code is not a verified skill. Prefer meaningful multi-action
phases and the complete successful full_task prefix, repeating its exact index span
when independently confirmed. Macro invocations expand to the indexed primitive
actions, so they can supply additional evidence for the same exact program. Do not
propose a new parameter sequence that has not physically executed.'''


def generate(pro, packet, prior, library, limits, output, *, max_actions, physics_s,
             world_model=None, rgb_path=None):
    context = generation_context(packet, prior, library, limits, [t['function'] for t in TOOLS],
        max_actions=max_actions, physics_s=physics_s,
        before_episode=max((r['episode'] for r in prior), default=0)+1)
    applicable = context['skill_reuse']['applicable_skill_ids']
    preferred = next((s for s in context['verified_skills']
                      if s['skill_id'] == context['skill_reuse']['preferred_skill_id']), None)
    system = EVOLUTION_SYSTEM
    if world_model is not None:
        candidates = {identity: library['skills'][identity]['program'] for identity in applicable}
        world_model_output = output.parent / 'world_model'
        forecast = world_model.forecast(rgb_path, packet, candidates, world_model_output)
        world_model_output.mkdir(exist_ok=True)
        save(world_model_output / 'forecast.json', {
            'status': 'available' if forecast else 'unavailable',
            'candidate_ids': list(candidates), 'forecasts': forecast,
            'checkpoint_sha256': world_model.checkpoint_sha256})
        if forecast:
            context['world_model_forecast'] = forecast
        system = system.replace('World Model Planning is disabled.',
            'Use any world_model_forecast entries as predicted evidence when choosing an applicable skill. '
            'Actual tool receipts and physics verify execution and success.')
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': json.dumps(context, allow_nan=False)}]
    output_budget = 4096 if preferred and preferred['level'] == 'full_task' else 16384
    for index in range(4):
        message, usage = pro.request({'model': pro.model, 'messages': messages,
            'thinking': {'type': 'enabled'}, 'reasoning_effort': 'high', 'max_tokens': output_budget,
            'stream': False, 'response_format': {'type': 'json_object'}}, output / f'proposal_{index:02d}')
        try:
            if usage.get('finish_reason') == 'length':
                output_budget = min(32768, output_budget * 2)
                raise ValueError('Truncated. Emit concise complete JSON/Python now, with less analysis.')
            value = json.loads(message['content']); source = value['code']
            validate_evolution_policy(source, library['skills'], require_visual_preload=True)
            if applicable and not uses_applicable_macro(source, applicable):
                raise ValueError('Reuse an applicable verified macro via tools.execute_skill; '
                                 'the first executable statement must be its unconditional call. '
                                 'Do not inline its motions. Preferred: ' + str(context['skill_reuse']['preferred_skill_id']))
            required = ['lift_8cm_observed', 'grasp_held_2s_verified', 'task_complete_verified']
            if any(k not in source for k in required):
                raise ValueError('Explicitly check all verifier keys: ' + ', '.join(required))
            save(output / 'provenance.json', {'source': 'Pro direct JSON.code', 'model': pro.model,
                'code_sha256': hashlib.sha256(source.encode()).hexdigest(), 'usage': usage,
                'thinking': 'enabled', 'reasoning_effort': 'high', 'pro_receives_images': False,
                'agent_revision': REVISION, 'context_characters': len(messages[1]['content']),
                'preferred_skill_id': context['skill_reuse']['preferred_skill_id']})
            return value
        except (ValueError, KeyError, TypeError) as exc:
            save(output / f'proposal_{index:02d}/validation_error.json', {'error': str(exc)})
            messages.extend([message, {'role': 'user', 'content': 'Correct the complete JSON/code: ' + str(exc)}])
    raise RuntimeError('Pro generation exhausted four recorded proposals; retry this round')


def main(root, seed_record=None, *, source_run=None, rounds=1, max_actions=48, physics_s=900.,
         world_model_checkpoint=None, world_model_adapter=None, policy_file=None, record_video=False):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    world_model = load_world_model(world_model_checkpoint, world_model_adapter)
    from .control import PhysicalSession
    from g1_controller_diagnostics.future import FutureWindowSonicPolicy
    from g1_controller_diagnostics.planner import SonicPlanner

    base_url = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
    flash_model = os.environ.get('DEEPSEEK_FLASH_MODEL', 'deepseek-flash')
    pro_model = os.environ.get('DEEPSEEK_PRO_MODEL', 'deepseek-v4-pro')
    observer = FlashObserver(DeepSeekClient(base_url=base_url, model=flash_model, max_tokens=2048))
    pro = DeepSeekClient(base_url=base_url, model=pro_model, max_tokens=16384)
    fixed_policy = Path(policy_file).read_text() if policy_file else None

    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    lock_dir = Path.home() / '.local/state/wb-rsi'; lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / (hashlib.sha256(str(root).encode()).hexdigest()[:20] + '.lock')).open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    harness_path = root / 'initial_harness.json'
    if not harness_path.exists():
        if source_run:
            initial = load_prior_run(source_run)
        elif seed_record is None:
            skill = json.loads((CODE / 'examples/verified_box_skill.json').read_text())
            initial = {'records': [], 'registry': {skill['skill_id']: skill}, 'memory': {},
                       'seed_source': 'bundled verified G1 box-transfer skill'}
        else:
            seed = json.loads(Path(seed_record).read_text())
            from .evolution_memory import _completed_trial
            if not _completed_trial(seed)or(Path(seed_record).parent/'warm_start_lineage.json').exists():
                raise ValueError('Seed must be a completed cold Agent exploration; operator calibration is not RSI experience')
            seed = {k: deepcopy(seed[k]) for k in ('outcome', 'verification', 'actions', 'failure_reason', 'physics_s', 'max_verified_grip_dwell_s') if k in seed}
            seed.update(episode=0, split='exploration', status='completed', source=str(seed_record),
                        policy_source=(Path(seed_record).parent / 'policy.py').read_text())
            initial = {'records': [seed], 'registry': {}, 'memory': {'lessons': [], 'next_hypothesis': ''}}
        save(harness_path, initial)
    initial = json.loads(harness_path.read_text()); seeds = initial['records']
    from .calibrated_box_tools import VERSION as PALM_LIFT_VERSION
    from .wholebody_carry import VERSION as LIFT_VERSION
    from .control_profile import current_profile
    config = {'schema': 'wb_rsi_complete_box_transfer_v1', 'rounds': rounds, 'max_actions': max_actions,
        'control_profile':current_profile(world_model_enabled=world_model is not None),
        'max_observations': 32, 'physics_limit_s': physics_s, 'layout_before_reset': box_layout(),
        'world_model_enabled': world_model is not None, 'vision_model': flash_model, 'decision_model': pro_model,
        'record_video': record_video,
        'policy_mode': 'recorded_policy' if fixed_policy is not None else 'live_pro',
        'policy_sha256': hashlib.sha256(fixed_policy.encode()).hexdigest() if fixed_policy is not None else None,
        'pro_receives_images': False, 'code_thinking': 'enabled', 'code_reasoning_effort': 'high',
        'code_output_budget': [4096, 32768], 'consolidation_thinking': 'disabled',
        'consolidation_output_budget': 4096, 'initial_completed_experience': len(seeds),
        'initial_learned_skills': len(initial['registry']),
        'seed_source': initial.get('seed_source') or str(source_run or seed_record),
        'source_experience_friction': initial.get('source_friction'), 'group_size': 5,
        'fresh_visual_contact_and_preload_required': True,
        'palm_tool_version':PALM_LIFT_VERSION,'loaded_controller_version':LIFT_VERSION,
        'loaded_contact_noslip_iterations':3,'default_post_visual_grip_goal_n':10.,
        'operator_calibration_is_rsi_experience':False,
        'loaded_controller':'measured point-contact whole-body inverse dynamics',
        'skill_promotion': 'same exact program with verified local outcome in >=2 distinct completed rounds',
        'frozen_sonic_weights_and_original_motor_gains_limits': True,
        'full_task_verifier_unchanged': True, 'single_initial_descent': True,
        'success_requires_original_table_and_requested_upright_transport':True,
        'agent_revision': REVISION,
        'skill_reuse_policy': 'Prefer applicable verified macro; compact past evidence; guarded expanded execution',
        'early_stop_on_success': False, 'source_code': str(CODE), 'started_at': time.time()}
    if world_model is not None:
        config['world_model_config'] = {'adapter': world_model.adapter, 'checkpoint_sha256': world_model.checkpoint_sha256}
    if (root / 'protocol.json').exists():
        previous = json.loads((root / 'protocol.json').read_text())
        resume_keys = ('schema', 'rounds', 'max_actions', 'physics_limit_s', 'layout_before_reset',
                       'palm_tool_version', 'loaded_controller_version', 'control_profile', 'agent_revision',
                       'world_model_enabled', 'world_model_config', 'vision_model', 'decision_model', 'policy_mode', 'policy_sha256')
        if any(previous.get(k) != config.get(k) for k in resume_keys):
            raise ValueError('Resume cannot change the task protocol')
    else: save(root / 'protocol.json', config)
    progress(root, 'loading_models', completed=len(completed_records(root)), scheduled=rounds)
    controller = FutureWindowSonicPolicy(CODE / 'assets/sonic_table4')
    planner = SonicPlanner(CODE / 'assets/sonic_native_planner/planner_sonic.onnx')

    def execute(number, directory, prior, library):
        started = time.time()
        with PhysicalSession(directory / 'execution', physics_limit_s=physics_s, record_video=record_video,
                             policy=controller, planner=planner) as session:
            session.execute('hold', {'seconds': 2.})
            packet = observer(session, directory / 'initial_observation')
            limits = {n: session.ep.model.jnt_range[j].tolist() for n, j in zip(session.ep.body_joint_names, session.ep._body_ids)}
            progress(root, 'generating_policy', completed=number-1, scheduled=rounds, episode=number)
            if fixed_policy is None:
                value = generate(pro, packet, prior, library, limits, directory / 'generation',
                                 max_actions=max_actions, physics_s=physics_s, world_model=world_model,
                                 rgb_path=directory / 'initial_observation/robot.jpg')
            else:
                validate_evolution_policy(fixed_policy, library['skills'], require_visual_preload=True)
                value = {'code': fixed_policy}
            source = value['code']; (directory / 'policy.py').write_text(source)
            def update(phase, **extra):
                progress(root, phase, completed=number-1, scheduled=rounds, episode=number,
                         memory_records=len(prior), verified_skills=len(library['skills']), **extra)
            tools = EvolvingTools(session, directory / 'execution', observer=observer,
                max_actions=max_actions, max_observations=32, skills=library['skills'], progress=update,
                control_file=root / 'CONTROL', require_visual_preload=True)
            tools.last_grip_visual = deepcopy(packet)
            report = execute_policy(source, tools)
            report['macro_calls'] = deepcopy(tools.macro_calls)
            if 'DeepSeek API request failed' in (report['runtime_error'] or ''):
                raise RuntimeError('Vision API interrupted execution; retry with a fresh scene')
            public = [observation_summary(packet)]
            for path in sorted((directory / 'execution').glob('observe_*/public_observation.json')):
                public.append(observation_summary(json.loads(path.read_text())))
            full_sequence=bool(report['verified_full_task']and report['verification'].get('requested_full_sequence_verified',False))
            reason=failure_reason(session,report['runtime_error']or 'generated_policy_returned')
            if not full_sequence and reason is None:
                reason='released_placement_without_required_upright_loaded_transport'
            result = {'episode': number, 'status': 'completed', 'split': 'exploration',
                'agent_revision': REVISION,
                'outcome': 'success' if full_sequence else 'failure',
                'source_memory_version': len(prior), 'verified_skills_at_start': len(library['skills']),
                'hypothesis': value.get('hypothesis'), 'concrete_change': value.get('concrete_change'),
                'verification': report['verification'], 'failure_reason': reason,
                'stop_reason': report['runtime_error'] or 'generated_policy_returned', 'actions': tools.actions,
                'execution_report': report, 'policy_source': source, 'public_observations': public[-8:],
                'physics_s': float(session.ep.data.time), 'wall_s': time.time()-started,
                'wall_s_scope': 'completed attempt before session close and post-round consolidation',
                'generation_usage_scope': 'all recorded generation proposals across this round attempts',
                'max_verified_grip_dwell_s': float(session.ep.max_grip_dwell_s),
                'max_full_palm_grip_dwell_s':float(session.ep.max_palm_grip_dwell_s),
                'source_context': {'friction': session.ep.layout['friction'],
                    'palm_tool_version':PALM_LIFT_VERSION,'loaded_controller_version':LIFT_VERSION,
                    'control_profile_revision':config['control_profile']['revision']},
                'code_generated_by': pro_model if fixed_policy is None else None}
            covered = sum(c['end_action'] - c['start_action'] for c in tools.macro_calls)
            result.update(macro_invocations=len(tools.macro_calls),
                          macros_completed=sum(c['completed'] for c in tools.macro_calls),
                          primitive_action_calls=len(tools.actions),
                          policy_action_calls=len(tools.actions)-covered+len(tools.macro_calls),
                          **generation_metrics(directory.parent, round_attempts=True))
        return result

    def consolidate(record, directory, prior, memory):
        if fixed_policy is not None:
            return {'lessons': [], 'next_hypothesis': '', 'skill_proposals': [], 'review_mode': 'disabled_for_replay'}
        compact = compact_record(record)
        context = {'context_revision': REVISION, 'previous_memory': memory,
                   'completed_round': {k: v for k, v in compact.items() if k not in ('actions', 'public_observation_history')},
                   'indexed_current_actions': compact['actions'],
                   'public_observation_history': compact['public_observation_history'],
                   'macro_invocations': record.get('execution_report', {}).get('macro_calls', []),
                   'past_outcomes': [{'episode': r['episode'], 'outcome': r.get('outcome'), 'failure_reason': r.get('failure_reason')}
                                     for r in prior if r.get('status') == 'completed']}
        messages = [{'role': 'system', 'content': REVIEW_SYSTEM}, {'role': 'user', 'content': json.dumps(context, allow_nan=False)}]
        for index in range(3):
            message, _ = pro.request({'model': pro.model, 'messages': messages,
                'thinking': {'type': 'disabled'}, 'max_tokens': 4096, 'stream': False,
                'response_format': {'type': 'json_object'}}, directory / f'proposal_{index:02d}')
            try:
                value = json.loads(message['content'])
                if not isinstance(value.get('lessons'), list) or not isinstance(value.get('skill_proposals'), list):
                    raise ValueError('lessons and skill_proposals must be arrays')
                if any(not isinstance(s, str) or len(s) > 1200 for s in value['lessons']):
                    raise ValueError('Use concise string lessons')
                if not isinstance(value.get('next_hypothesis', ''), str): raise ValueError('next_hypothesis must be text')
                return value
            except (ValueError, TypeError) as exc:
                messages.extend([message, {'role': 'user', 'content': 'Correct the JSON: ' + str(exc)}])
        raise RuntimeError('Invalid Pro consolidation; retry review without repeating physics')

    return run_rounds(root, rounds=rounds, seeds=seeds, execute=execute, consolidate=consolidate,
                      initial_registry=initial['registry'], initial_memory=initial['memory'],
                      world_model_enabled=world_model is not None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed-record', type=Path)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--max-actions', type=int, default=48)
    parser.add_argument('--physics-s', type=float, default=900.)
    parser.add_argument('--world-model-checkpoint', type=Path, help='Optional task-compatible World Model Planning checkpoint')
    parser.add_argument('--world-model-adapter', help='Optional World Model Planning backend factory as module:factory')
    parser.add_argument('--policy-file', type=Path, help='Replay a checked policy with live Flash observations')
    parser.add_argument('--video', action='store_true', help='Write an optional full-length physics video (requires ffmpeg)')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    if args.policy_file and (args.world_model_checkpoint or args.world_model_adapter):
        parser.error('World Model Planning forecasts are available only with live Pro policy generation')
    main(args.root, args.seed_record, source_run=args.source_run, rounds=args.rounds,
         max_actions=args.max_actions, physics_s=args.physics_s,
         world_model_checkpoint=args.world_model_checkpoint, world_model_adapter=args.world_model_adapter,
         policy_file=args.policy_file, record_video=args.video)
