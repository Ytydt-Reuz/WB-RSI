"""Actor boundary, finite motion parameters and strictly past exploration memory."""
from copy import deepcopy
import math

MAX_THUMB_FOLD_RAD = .724312  # Shared left/right Dex3 thumb_1 physical range.


def verified_requested_task(verification):
    return bool(verification.get('task_complete_verified') and
        verification.get('requested_full_sequence_verified') and not any(
            verification.get(key,False)for key in('fall','invalid_physics','posture_violation')))


def memory_before(records, episode):
    return deepcopy([r for r in records if r.get('split') == 'exploration'
                     and type(r.get('episode')) is int and r['episode'] < episode])


def public_packet(observation):
    keys = ('camera', 'target_measurement', 'proprioception', 'time_s', 'physics_step',
            'robot_fk', 'last_issued', 'task_prior')
    return {k: deepcopy(observation[k]) for k in keys if k in observation}


def number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a finite numeric parameter')
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'Motion parameter must be within [{low}, {high}]')


def vector(value, low, high):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError('Expected exactly three coordinates')
    for n in value:
        number(n, low, high)


def validate_action(name, params):
    allowed = {
        'observe': set(), 'forward_step': set(), 'bend_to_view_box': set(),
        'prepare_box_hug': set(), 'hug_box': set(), 'hold': {'seconds'},
        'tighten_box_grip': {'step_m', 'steps'},
        'upright_carry': set(), 'place_box_on_table': set(),
        'body_motion': {'mode', 'height', 'hold_s', 'preserve_arms'},
        'reach_box': {'gap_m', 'offset_xyz_m', 'seconds', 'palm_roll_rad'},
        'move_palms': {'delta', 'seconds', 'left_delta', 'right_delta'},
        'set_hands': {'finger_curl', 'thumb_fold', 'seconds'},
        'joint_move': {'joints', 'seconds'}, 'finish': {'reason'},
        'execute_skill': {'skill_id'},
    }
    if name not in allowed or not isinstance(params, dict) or set(params) - allowed[name]:
        raise ValueError('Unknown primitive or unexpected argument')
    if 'seconds' in params:
        number(params['seconds'], .1, 6.)
    if name == 'tighten_box_grip':
        number(params.get('step_m', .005), .002, .01)
        if type(params.get('steps', 2)) is not int or not 1 <= params.get('steps', 2) <= 3:
            raise ValueError('Use 1..3 bounded inward preload steps')
    if name == 'body_motion':
        mode = params.get('mode')
        if type(mode) is not int or mode not in (0, 4):
            raise ValueError('Use forward_step for walking; body modes are 0 stand and 4 feet-supported squat; kneeling is disabled')
        number(params.get('height', .5), .4, .8)
        number(params.get('hold_s', 1.), 0., 3.)
        if 'preserve_arms' in params and type(params['preserve_arms']) is not bool:
            raise ValueError('preserve_arms must be a boolean')
    if name == 'reach_box':
        number(params.get('gap_m', .24), .12, .5)
        vector(params.get('offset_xyz_m', [0., 0., 0.]), -.2, .2)
        if 'palm_roll_rad' in params:
            number(params['palm_roll_rad'], -1.5, 1.5)
    if name == 'move_palms':
        if not any(k in params for k in ('delta', 'left_delta', 'right_delta')):
            raise ValueError('A palm displacement is required')
        for key in ('delta', 'left_delta', 'right_delta'):
            if key in params:
                vector(params[key], -.2, .2)
    if name == 'set_hands':
        number(params.get('finger_curl', 0.), 0., 1.1)
        number(params.get('thumb_fold', 0.), 0., MAX_THUMB_FOLD_RAD)
    if name == 'joint_move':
        joints = params.get('joints')
        if not isinstance(joints, dict) or not joints or len(joints) > 29:
            raise ValueError('Named body joint targets are required')
        for key, value in joints.items():
            if not isinstance(key, str) or not key.endswith('_joint'):
                raise ValueError('Use exact body joint names')
            number(value, -3.2, 3.2)
    if name == 'finish' and not isinstance(params.get('reason', ''), str):
        raise ValueError('Finish reason must be text')
    if name == 'execute_skill' and not isinstance(params.get('skill_id'), str):
        raise ValueError('A verified skill identity is required')
    return deepcopy(params)
