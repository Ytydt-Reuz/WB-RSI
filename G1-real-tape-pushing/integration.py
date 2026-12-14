"""G1 tape-pushing hardware interface. Importing this module never enables motors."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic_ns
from typing import Callable, Protocol
from uuid import uuid4

import numpy as np

from g1_io import Detection, Frame, State
from sonic import HZ, Reference, pose_packets
from world_model_planning import Observation, Predictor, Transition, select_skill

SKILLS = ('approach_push', 'short_push', 'recenter_push')


@dataclass(frozen=True)
class Limits:
    lower: np.ndarray       # All three arrays in BODY29 order.
    upper: np.ndarray
    speed: np.ndarray       # rad/s
    root_speed: float       # rad/s
    max_duration_s: float
    max_age_ns: int
    max_skew_ns: int
    calibration_id: str
    confidence: float

    def __post_init__(self):
        for v in (self.lower, self.upper, self.speed):
            if not isinstance(v, np.ndarray) or v.shape != (29,) or not np.isfinite(v).all():
                raise ValueError('Supply 29 finite body limits')
        if (np.any(self.lower >= self.upper) or np.any(self.speed <= 0)
                or not np.isfinite([self.root_speed, self.max_duration_s, self.max_age_ns, self.max_skew_ns]).all()
                or min(self.root_speed, self.max_duration_s, self.max_age_ns, self.max_skew_ns) <= 0
                or not self.calibration_id or not 0 < self.confidence <= 1):
            raise ValueError('Invalid deployment limits')


class SonicDeployment(Protocol):
    """Site controller owns balance, hardware limits, watchdog and emergency stop."""
    def ready(self) -> bool: ...
    def plan(self, skill: str, state: State, target: Detection) -> Reference: ...
    def next_frame_index(self) -> int: ...
    def stream_and_wait(self, packets: tuple[bytes, ...], *, hz: int,
                        state_ns: int, frame_ns: int) -> bool: ...
    def stop(self) -> None: ...


@dataclass
class Ports:
    # One synchronized pair per call. Wait for both samples to be newer than after_ns.
    read: Callable[[int], tuple[Frame, State]]
    locate: Callable[[Frame, State], Detection | None]
    controller: SonicDeployment
    limits: Limits
    clock: Callable[[], int] = monotonic_ns
    world_model: Predictor | None = None
    on_transition: Callable[[Transition], None] | None = None


def fresh(ports, frame, state, after):
    now = ports.clock()
    times = frame.time_ns, state.time_ns
    if (not all(isinstance(t, (int, np.integer)) and after < int(t) <= now for t in times)
            or int(now)-min(map(int, times)) > ports.limits.max_age_ns
            or abs(int(times[0])-int(times[1])) > ports.limits.max_skew_ns):
        raise ValueError('Stale, unsynchronized or repeated observation')


def observe(ports, after):
    frame, state = ports.read(after)
    fresh(ports, frame, state, after)
    if (frame.calibration_id != ports.limits.calibration_id or frame.rgb.dtype != np.uint8
            or frame.rgb.ndim != 3 or frame.rgb.shape[2] != 3 or frame.rgb.size == 0):
        raise ValueError('Unexpected camera calibration or RGB format')
    if frame.depth_m is not None and frame.depth_m.shape != frame.rgb.shape[:2]:
        raise ValueError('Expected registered depth')
    for v in (state.q, state.dq):
        if v.shape != (29,) or not np.isfinite(v).all():
            raise ValueError('Invalid measured state')
    if state.root_wxyz.shape != (4,) or not np.isclose(np.linalg.norm(state.root_wxyz), 1, atol=1e-4):
        raise ValueError('Invalid measured orientation')
    target = ports.locate(frame, state)
    if target is None or not ports.limits.confidence <= target.confidence <= 1:
        raise ValueError('No reliable tape and goal measurement')
    if (np.shape(target.tape_xy) != (2,) or np.shape(target.goal_xy) != (2,)
            or not np.isfinite([*target.tape_xy, *target.goal_xy, target.radius, target.half_width]).all()
            or not 0 < target.radius < target.half_width or type(target.hand_clear) is not bool):
        raise ValueError('Invalid table measurement')
    fresh(ports, frame, state, after)
    return frame, state, target


def policy(order):
    if not isinstance(order, (list, tuple)) or len(order) != len(SKILLS) \
            or not all(isinstance(x, str) for x in order) or set(order) != set(SKILLS):
        raise ValueError('Expected each registered skill exactly once')
    return tuple(order)


def episode(ports, order=SKILLS, *, enable_motion=False):
    """Each local push skill includes hand withdrawal. A new observation verifies it."""
    if enable_motion is not True:
        raise PermissionError('Motion disabled. For observation only, call observe().')
    ctl = ports.controller
    transitions = []
    try:
        result = _execute(ports, order, transitions)
    finally:
        ctl.stop()
    if ports.on_transition is not None:
        for transition in transitions:
            ports.on_transition(transition)
    return result


def _execute(ports, order, transitions):
    ctl = ports.controller
    history = []
    pending = None
    after = -1
    next_index = 0
    remaining = list(policy(order))
    while True:
        if ctl.ready() is not True:
            raise RuntimeError('Controller not ready')
        frame, state, target = observe(ports, after)
        observation = Observation(frame, state, target)
        if pending is not None:
            transitions.append(Transition(*pending, deepcopy(observation)))
            pending = None
        gap = np.asarray(target.tape_xy) - target.goal_xy
        history.append({'offset_m': gap.tolist(), 'hand_clear': target.hand_clear})
        if np.max(abs(gap))+target.radius <= target.half_width:
            if not target.hand_clear:
                raise RuntimeError('Tape inside but hand clearance unverified')
            _, _, check = observe(ports, ports.clock())
            other = np.asarray(check.tape_xy) - check.goal_xy
            if (not check.hand_clear or np.max(abs(other))+check.radius > check.half_width
                    or np.linalg.norm(other-gap) > .005):
                raise RuntimeError('Unstable confirmation')
            history.append({'offset_m': other.tolist(), 'hand_clear': True})
            return {'success': True, 'steps': history}
        if not remaining:
            break
        model = ports.world_model if len(remaining) > 1 else None
        names = remaining if model is not None else remaining[:1]
        refs = {name: deepcopy(ctl.plan(name, state, target)) for name in names}
        first = ctl.next_frame_index()
        if first < next_index:
            raise ValueError('Repeated SONIC frame index')
        blocks = {name: pose_packets(ref, state, ports.limits, first)
                  for name, ref in refs.items()}
        skill = (select_skill(model, observation, refs, hz=HZ)
                 if model is not None else names[0])
        packets = blocks[skill]
        before = deepcopy(observation) if ports.on_transition is not None else None
        next_index = first + len(packets)
        if ctl.ready() is not True:
            raise RuntimeError('Controller lost readiness')
        fresh(ports, frame, state, after)
        if ctl.stream_and_wait(packets, hz=HZ, state_ns=state.time_ns,
                               frame_ns=frame.time_ns) is not True:
            raise RuntimeError('Execution not acknowledged')
        history[-1]['skill'] = skill
        after = ports.clock()
        remaining.remove(skill)
        if before is not None:
            pending = (before, skill, refs[skill])
    return {'success': False, 'steps': history}


def deepseek_update(directory, order, outcomes, client=None):
    """Call the shared DeepSeek transport only between stopped episodes."""
    if client is None:
        import os
        import sys
        sys.path.append(str(Path(__file__).resolve().parents[1] / 'G1-box-transfer'))
        from g1_deepseek_rsi.client import DeepSeekClient
        client = DeepSeekClient(model=os.getenv('DEEPSEEK_PRO_MODEL', 'deepseek-v4-pro'))
    prompt = ('Rank the existing G1 tape push skills for the next episode. Each pushes and '
              'withdraws. Choose a permutation of the previous order, optimizing verified '
              'success then fewer attempts. Return JSON with order (array) and lesson (string).')
    data = {'previous_order': policy(order), 'episodes': outcomes[-10:]}
    payload = {'model': client.model, 'messages': [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': json.dumps(data, allow_nan=False)}],
        'response_format': {'type': 'json_object'}, 'max_tokens': 512,
        'thinking': {'type': 'disabled'}, 'stream': False}
    msg, _ = client.request(payload, Path(directory)/('deepseek_'+uuid4().hex))
    reply = json.loads(msg['content'])
    if (not isinstance(reply, dict) or set(reply) != {'order', 'lesson'}
            or not isinstance(reply['lesson'], str)):
        raise ValueError('Invalid policy response')
    return {'order': list(policy(reply['order'])), 'lesson': reply['lesson'][:500]}


def run_round(ports, directory, *, enable_motion=False, update=False, client=None):
    """Run exactly one episode per call. Persist validated ordering for the next call."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    memory = root/'memory.json'
    previous = json.loads(memory.read_text()) if memory.exists() else {'order': list(SKILLS)}
    order = policy(previous['order'])
    result = episode(ports, order, enable_motion=enable_motion)
    record = {'order': list(order), **result}
    log = root/'episodes.jsonl'
    with log.open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
    if update and any('skill' in s for s in result['steps']):
        outcomes = [json.loads(line) for line in log.read_text().splitlines()]
        candidate = deepseek_update(root, order, outcomes, client)
        temp = memory.with_suffix('.tmp')
        temp.write_text(json.dumps(candidate, indent=2)+'\n')
        temp.replace(memory)
    return record
