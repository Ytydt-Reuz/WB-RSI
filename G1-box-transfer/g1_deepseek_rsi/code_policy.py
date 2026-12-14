"""Limited Python feedback policies over the existing robot-tool boundary."""
import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

from .client import TOOLS
from .contracts import memory_before, validate_action,verified_requested_task

TOOL_NAMES = {t['function']['name'] for t in TOOLS}
API_NAMES = TOOL_NAMES | {'verification'}
SAFE_BUILTINS = {n: v for n, v in {'abs': abs, 'min': min, 'max': max, 'len': len,
    'range': range, 'float': float, 'int': int, 'bool': bool, 'round': round,
    'sum': sum, 'all': all, 'any': any}.items()}


class PolicyBudgetError(RuntimeError):
    pass


def _check_range(node):
    try:
        values = [ast.literal_eval(v) for v in node.args]
        if node.keywords or not values or any(type(v) is not int for v in values) or len(range(*values)) > 32:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError('range needs literal integer bounds with at most 32 iterations') from None


def validate_policy(source):
    if not isinstance(source, str) or len(source) > 24000:
        raise ValueError('Policy must be Python text of at most 24000 characters')
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f'Invalid Python at line {exc.lineno}: {exc.msg}') from exc
    bodies = [n for n in tree.body if not (isinstance(n, ast.Expr) and
              isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    if len(bodies) != 1 or not isinstance(bodies[0], ast.FunctionDef) or bodies[0].name != 'policy':
        raise ValueError('Define exactly one function: def policy(tools)')
    func = bodies[0]
    args = func.args
    if (func.decorator_list or func.returns or args.posonlyargs or args.kwonlyargs or
        args.vararg or args.kwarg or args.defaults or args.kw_defaults or
        len(args.args) != 1 or args.args[0].arg != 'tools' or args.args[0].annotation):
        raise ValueError('Policy signature must be def policy(tools), without decorators or annotations')
    allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Expr, ast.Assign,
        ast.AugAssign, ast.If, ast.For, ast.Return, ast.Break, ast.Continue, ast.Pass,
        ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict,
        ast.Subscript, ast.Slice, ast.Attribute, ast.Call, ast.keyword,
        ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
        ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)
    nodes = list(ast.walk(tree))
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    if len(nodes) > 2400:
        raise ValueError('Policy is too large')
    for node in nodes:
        if not isinstance(node, allowed):
            raise ValueError(f'Unsupported policy syntax: {type(node).__name__}')
        if isinstance(node, ast.FunctionDef) and node is not func:
            raise ValueError('Nested or extra functions are not supported')
        if isinstance(node, ast.Name):
            if node.id.startswith('_') and node.id != '_':
                raise ValueError('Private names are not part of the robot API')
            if node.id == 'tools' and not (isinstance(parents.get(node), ast.Attribute) and
                                          parents[node].value is node):
                raise ValueError('Use tools only as the receiver of a public API call')
            if isinstance(node.ctx, ast.Store) and node.id in SAFE_BUILTINS:
                raise ValueError('Do not replace policy builtins')
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (int, float)) and (not math.isfinite(value) or abs(value) > 1000):
                raise ValueError('Numeric constants must be finite and within +/-1000')
            if isinstance(value, str) and len(value) > 5000:
                raise ValueError('Policy string is too long')
        if isinstance(node, ast.Attribute):
            parent = parents.get(node)
            if not (isinstance(parent, ast.Call) and parent.func is node):
                raise ValueError('Attributes may only be used as direct allowed method calls')
            is_tool = isinstance(node.value, ast.Name) and node.value.id == 'tools'
            if (is_tool and node.attr not in API_NAMES) or (not is_tool and node.attr != 'get'):
                raise ValueError('Only robot API methods and dictionary .get are available')
        if isinstance(node, ast.Call):
            if any(k.arg is None for k in node.keywords):
                raise ValueError('Do not use **kwargs expansion')
            if isinstance(node.func, ast.Name):
                if node.func.id not in SAFE_BUILTINS:
                    raise ValueError('Only documented numeric builtins may be called')
                if node.func.id == 'range':
                    _check_range(node)
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError('Indirect function calls are not supported')
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'tools' and node.args:
                raise ValueError('Robot API arguments must be named keyword arguments')
        if isinstance(node, ast.For):
            iterator = node.iter
            if isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name) and iterator.func.id == 'range':
                _check_range(iterator)
            else:
                try:
                    literal = ast.literal_eval(iterator)
                    if not isinstance(literal, (list, tuple)) or len(literal) > 8 or not all(
                        isinstance(v, (int, float, bool, str, type(None))) for v in literal):
                        raise ValueError
                except (ValueError, TypeError):
                    raise ValueError('For loops need a small literal tuple/list or literal range') from None
            ancestor, depth = parents.get(node), 1
            while ancestor is not None:
                depth += isinstance(ancestor, ast.For)
                ancestor = parents.get(ancestor)
            if depth > 2:
                raise ValueError('At most two nested for loops are supported')
    return tree


def _save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class PolicyTools:
    """The generated program receives this facade, never the scene or API client."""
    def __init__(self, session, output, *, observer, max_actions=24, max_observations=24, skills=None, progress=None):
        self._session = session
        self._output = Path(output); self._output.mkdir(parents=True, exist_ok=True)
        self._observer = observer
        self._max_actions, self._max_observations = max_actions, max_observations
        self._observations, self._finished = 0, False
        self._skills = skills or {}
        self._progress = progress
        self.actions = []

    def _check(self):
        if self._finished or self._session.ep.done:
            raise PolicyBudgetError('Policy stopped or physical episode ended')

    def verification(self):
        return deepcopy(self._session.milestones())

    def observe(self):
        self._check()
        if self._observations >= self._max_observations:
            raise PolicyBudgetError('Policy observation budget exhausted')
        if self._observer is None:
            raise RuntimeError('A Flash observer is required; no single-model fallback')
        index = self._observations; self._observations += 1
        if self._progress:
            self._progress('flash_observation', observations=self._observations,
                           tool_calls=len(self.actions), physics_s=float(self._session.ep.data.time))
        packet = self._observer(self._session, self._output / f'observe_{index:03d}')
        packet = deepcopy(packet); packet['verification'] = self.verification()
        return packet

    def _act(self, name, parameters):
        self._check()
        if len(self.actions) >= self._max_actions:
            raise PolicyBudgetError('Policy action budget exhausted')
        before = self._session.ep.physics_steps
        try:
            params = validate_action(name, parameters)
            if name == 'execute_skill':
                skill = self._skills.get(params['skill_id'])
                if skill is None:
                    raise ValueError('Only prior physically verified skill identities are available')
                results = []
                for step in skill['program']:
                    if self._session.ep.done:
                        break
                    if step['name'] == 'execute_skill':
                        raise ValueError('Verified skill programs must be flattened')
                    results.append(self._session.execute(step['name'], step['parameters']))
                result = {'skill_subresults': results, 'verification': self.verification()}
            else:
                result = self._session.execute(name, params)
            result['ok'] = True
        except (ValueError, KeyError, RuntimeError) as exc:
            result = {'ok': False, 'error': str(exc), 'verification': self.verification()}
        result['physics_steps_executed'] = self._session.ep.physics_steps - before
        self.actions.append({'name': name, 'parameters': deepcopy(parameters), 'result': result})
        _save(self._output / 'actions.json', self.actions)
        if self._progress:
            self._progress('action_completed', latest_action=name, latest_result=result,
                           tool_calls=len(self.actions), physics_s=float(self._session.ep.data.time))
        if name == 'finish' and result['ok']:
            self._finished = True
        return deepcopy(result)

    def __getattr__(self, name):
        if name in TOOL_NAMES - {'observe'}:
            return lambda **parameters: self._act(name, parameters)
        raise AttributeError(name)


def execute_policy(source, tools):
    tree = validate_policy(source)
    namespace = {'__builtins__': SAFE_BUILTINS.copy()}
    exec(compile(tree, '<g1_generated_policy>', 'exec'), namespace)
    previous = sys.gettrace()
    counter, returned, error = 0, None, None

    def trace(frame, event, arg):
        nonlocal counter
        if frame.f_code.co_filename != '<g1_generated_policy>':
            return None
        if event == 'line':
            counter += 1
            if counter > 20000:
                raise PolicyBudgetError('Policy computation budget exhausted')
        return trace

    try:
        sys.settrace(trace)
        returned = namespace['policy'](tools)
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    finally:
        sys.settrace(previous)
    try:
        json.dumps(returned, allow_nan=False)
    except (TypeError, ValueError):
        returned = {'non_json_return_type': type(returned).__name__}
    verification = tools.verification()
    report = {'policy_return': returned, 'runtime_error': error, 'verification': verification,
              'verified_full_task': verified_requested_task(verification),
              'tool_calls': len(tools.actions), 'observations': tools._observations}
    _save(tools._output / 'execution_report.json', report)
    return report


PUBLIC_FEEDBACK = {'ok', 'error', 'physics_time_s', 'physics_steps_executed', 'verification',
    'step_verified', 'actual_forward_m', 'actual_lateral_m', 'stable_stop_verified',
    'view_verified', 'target_measurement', 'target_visible', 'target_pixel_count',
    'camera_down_deg_after', 'stable_support_verified'}
PUBLIC_FEEDBACK |= {'preparation_verified', 'hug_geometry', 'inward_motion_observed',
    'palm_gap_before_m', 'palm_gap_after_m', 'current_bilateral_contact',
    'bilateral_hug_contact_verified', 'controller_mode', 'new_controller_software_mode'}


def compact_experience(records, *, before_episode):
    result = []
    for row in memory_before(records, before_episode):
        if row.get('status') != 'completed':
            continue
        item = {k: deepcopy(row[k]) for k in ('episode', 'outcome', 'verification',
                'failure_reason', 'stop_reason', 'physics_s', 'policy_source') if k in row}
        item['actions'] = [{'name': a['name'], 'parameters': deepcopy(a.get('parameters')),
                           'result': {k: deepcopy(v) for k, v in a.get('result', {}).items()
                                      if k in PUBLIC_FEEDBACK}}
                          for a in row.get('actions', [])]
        result.append(item)
    return result


def export_trace(actions, path, *, outcome):
    lines = ['# Mechanical export of recorded tool calls; not a synthesized feedback policy.',
             f'# Source attempt outcome: {outcome}. This file is not a success certificate.',
             'def policy(tools):']
    for i, action in enumerate(actions):
        name, params = action['name'], action.get('parameters')
        if name not in TOOL_NAMES or not isinstance(params, dict) or not all(k.isidentifier() for k in params):
            lines.append(f'    # Source call {i+1} had no valid parsed tool arguments; not executed.')
            continue
        status = 'accepted' if action.get('result', {}).get('ok') else 'rejected'
        lines.append(f'    # Source call {i+1}: {status}.')
        arguments = ', '.join(f'{key}={value!r}' for key, value in params.items())
        lines.append(f'    r_{i+1:03d} = tools.{name}({arguments})')
    lines.append('    return tools.verification()')
    source = '\n'.join(lines) + '\n'
    validate_policy(source)
    Path(path).write_text(source)
    return source
