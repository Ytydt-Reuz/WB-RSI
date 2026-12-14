"""Reusable macros stay inside the existing physical robot API and budgets."""
import ast
from copy import deepcopy
import time

from .code_policy import PolicyTools, PolicyBudgetError, validate_policy
from .contracts import verified_requested_task, validate_action
from .run import save
from .skill_reuse import initiation_matches, target_matches, stage_verified


def validate_evolution_policy(source, skills, *, require_visual_preload=False):
    tree = validate_policy(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    events = []
    for call in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)),
                       key=lambda n: (n.lineno, n.col_offset)):
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                and call.func.value.id == 'tools'):
            continue
        parent, loop = parents.get(call), False
        while parent is not None:
            loop |= isinstance(parent, ast.For); parent = parents.get(parent)
        name = call.func.attr
        if name == 'execute_skill':
            identity = next((k.value for k in call.keywords if k.arg == 'skill_id'), None)
            if not isinstance(identity, ast.Constant) or identity.value not in skills:
                raise ValueError('execute_skill requires a literal currently verified skill_id')
            program = skills[identity.value]['program']
        else:
            params = {}
            if name == 'body_motion':
                mode = next((k.value for k in call.keywords if k.arg == 'mode'), None)
                if not isinstance(mode, ast.Constant):
                    raise ValueError('body_motion mode must be literal 0 after hugging')
                params['mode'] = mode.value
            program = [{'name': name, 'parameters': params}]
        events.extend((step['name'], step['parameters'], loop) for step in program)
    names = [e[0] for e in events]
    if names.count('prepare_box_hug') != 1 or names.count('hug_box') != 1:
        raise ValueError('Expanded program must contain exactly one prepare_box_hug and one hug_box')
    if names.index('prepare_box_hug') >= names.index('hug_box'):
        raise ValueError('Prepare before hugging')
    if require_visual_preload:
        if 'tighten_box_grip' not in names or names.index('tighten_box_grip') < names.index('hug_box'):
            raise ValueError('After hug_box, use visual-contact tighten_box_grip before lifting')
        if 'body_motion' in names and names.index('body_motion') < names.index('tighten_box_grip'):
            raise ValueError('Apply the post-contact inward preload before standing')
    for index, (name, params, loop) in enumerate(events):
        if name == 'bend_to_view_box':
            raise ValueError('No preliminary observation squat')
        if name in ('prepare_box_hug', 'hug_box') and loop:
            raise ValueError('No repeat loops around preparation or hugging, including macros')
        if name == 'body_motion' and (index < names.index('hug_box') or params.get('mode') != 0):
            raise ValueError('Only post-hug standing lifts are allowed')
    return tree


class EvolvingTools(PolicyTools):
    def __init__(self, *args, control_file=None, require_visual_preload=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.prep_calls = self.hug_calls = 0
        self.control_file = control_file
        self.require_visual_preload = require_visual_preload
        self.last_grip_visual = None
        self.preload_completed = False
        self.macro_calls = []

    def observe(self):
        packet = super().observe()
        self.last_grip_visual = packet
        return packet

    def _check(self):
        super()._check()
        if self.control_file and self.control_file.read_text().strip() != 'continue':
            raise PolicyBudgetError('Operator requested stop')

    def _robot_state(self):
        ep = self._session.ep
        support = ep.robot_support.read(ep.data)
        return {'root_xyz_m': support['root_xyz_m'], 'body_q': ep.body_q.tolist(),
                'both_feet_loaded': support['both_feet_loaded'],
                'prepared': bool(self.prep_calls), 'hugged': bool(self.hug_calls)}

    def _act(self, name, parameters):
        self._check()
        if name == 'execute_skill':
            return self._execute_skill(parameters)
        if name == 'bend_to_view_box' or (name == 'body_motion' and parameters.get('mode') != 0):
            raise ValueError('Single initial descent: no preliminary look-squat or native squat')
        if name == 'prepare_box_hug' and (self.prep_calls or self.hug_calls):
            raise ValueError('Preparation may be attempted only once')
        if name == 'hug_box' and (self.prep_calls != 1 or self.hug_calls):
            raise ValueError('Prepare once before hugging once')
        if name == 'body_motion' and not self.hug_calls:
            raise ValueError('No standing reset before hugging')
        if name == 'body_motion' and self.require_visual_preload and not self.preload_completed:
            raise ValueError('Apply a verified post-visual-contact inward preload before standing')
        visual_evidence = None
        if name == 'tighten_box_grip':
            if not self.hug_calls:
                raise ValueError('Hug before post-visual-contact tightening')
            packet = self.last_grip_visual
            if packet is None or packet.get('physics_step') != self._session.ep.physics_steps:
                packet = self.observe()
            assessment = packet.get('flash_visual_observation', {}).get('observation', {}).get('hand_box_contact', {})
            visible = packet.get('target_measurement', {}).get('visible', False)
            forces = packet.get('robot_fk', {}).get('hand_lateral_contact_forces_n', {})
            apparent = all(assessment.get(s) in ('apparent_contact', 'near') for s in ('left', 'right'))
            supported_uncertainty = (all(assessment.get(s) in ('apparent_contact', 'near', 'uncertain') for s in ('left', 'right'))
                                     and all(forces.get(s, 0.) > .1 for s in ('left', 'right')))
            if not visible or not (apparent or supported_uncertainty):
                raise ValueError('Current Flash/RGB-D does not support bilateral box-contact preload')
            visual_evidence = {'physics_step': packet['physics_step'], 'hand_box_contact': assessment,
                               'source_model': packet['flash_visual_observation'].get('source_model', 'deepseek-flash'),
                               'tactile_support_for_uncertainty': not apparent}
        if name == 'forward_step' and self.prep_calls and not (
                self.hug_calls and self._session.ep.grip_dwell_s >= 2.
                and self.verification()['lift_8cm_observed'] and (
                    not getattr(self._session,'palm_grasp_active',False) or
                    getattr(self._session.ep,'palm_grip_dwell_s',0.)>=2.)):
            raise ValueError('No carrying without currently verified unsupported two-second grasp')
        before = self._robot_state()
        if name == 'prepare_box_hug': self.prep_calls += 1
        if name == 'hug_box': self.hug_calls += 1
        result = super()._act(name, parameters)
        result['current_two_second_grasp_verified'] = bool(self._session.ep.grip_dwell_s >= 2.)
        result['current_full_palm_two_second_grasp_verified'] = bool(getattr(self._session.ep,'palm_grip_dwell_s',0.)>=2.)
        result['full_palm_grasp_dwell_current_s'] = float(getattr(self._session.ep,'palm_grip_dwell_s',0.))
        result['full_palm_grasp_dwell_max_s'] = float(getattr(self._session.ep,'max_palm_grip_dwell_s',0.))
        result['grasp_dwell_current_s'] = float(self._session.ep.grip_dwell_s)
        result['grasp_dwell_max_s'] = float(getattr(self._session.ep, 'max_grip_dwell_s', self._session.ep.grip_dwell_s))
        if name == 'tighten_box_grip':
            result['visual_contact_evidence'] = visual_evidence
            self.preload_completed |= bool(result.get('preload_completed'))
        self.actions[-1]['robot_before'] = before
        self.actions[-1]['robot_after'] = self._robot_state()
        self.actions[-1]['result'] = deepcopy(result)
        save(self._output / 'actions.json', self.actions)
        return result

    def _execute_skill(self, parameters):
        started = time.monotonic()
        call = {'skill_id': parameters.get('skill_id'), 'start_action': len(self.actions),
                'start_physics_s': float(self._session.ep.data.time), 'completed': False,
                'status': 'running'}
        self.macro_calls.append(call)
        save(self._output / 'macro_calls.json', self.macro_calls)
        try:
            validate_action('execute_skill', parameters)
            skill = self._skills.get(parameters['skill_id'])
            if not skill or not skill.get('verified'):
                raise ValueError('Only physically verified prior skills are executable')
            if not initiation_matches(skill['initiation'], self._robot_state()):
                call['error'] = 'Skill initiation state does not match current robot state'
                return {'ok': False, 'error': call['error'], 'verification': self.verification()}
            if skill.get('initiation_target'):
                packet = self.last_grip_visual
                if packet is None or packet.get('physics_step') != self._session.ep.physics_steps:
                    packet = self.observe()
                if not target_matches(skill, packet):
                    call['error'] = 'Skill initiation RGB-D target does not match verified context'
                    return {'ok': False, 'error': call['error'], 'verification': self.verification()}
            results, failed = [], None
            for step in skill['program']:
                if self._session.ep.done:
                    break
                if step['name'] == 'execute_skill':
                    raise ValueError('Verified skill programs must be flattened')
                carrying = bool(self.prep_calls)
                result = self._act(step['name'], deepcopy(step['parameters']))
                results.append(result)
                if not stage_verified(step['name'], result, carrying=carrying):
                    failed = step['name']
                    break
            completion = False
            if results and len(results) == len(skill['program']) and failed is None:
                if skill['level'] == 'approach':
                    completion = results[-1].get('stable_stop_verified', False)
                elif skill['level'] == 'grasp':
                    completion = self._session.ep.grip_dwell_s >= 2. and (
                        not getattr(self._session, 'palm_grasp_active', False) or
                        getattr(self._session.ep, 'palm_grip_dwell_s', 0.) >= 2.)
                elif skill['level'] == 'full_task':
                    completion = verified_requested_task(self.verification())
            call['completed'] = bool(completion)
            if failed:
                call['failed_stage'] = failed
            receipt = deepcopy(results[-1]) if results else {}
            receipt.update(ok=bool(completion), skill_completion_verified=bool(completion),
                           skill_id=skill['skill_id'], skill_subresults=results,
                           verification=self.verification())
            if failed:
                receipt['failed_stage'] = failed
            return receipt
        except Exception as exc:
            call['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            call.update(status='completed' if call['completed'] else 'rejected_or_incomplete',
                        end_action=len(self.actions), end_physics_s=float(self._session.ep.data.time),
                        wall_s=time.monotonic() - started)
            save(self._output / 'macro_calls.json', self.macro_calls)
