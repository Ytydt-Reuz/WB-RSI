"""Shared native-G1 executor with causal observed-frame/issued-command recording."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .bottle import plan_sweep
from .scene import G1Episode
from .sonic import DEFAULT_Q, JOINT_NAMES, SonicPolicy, reorder_joints
from .world_model import ObservedHistory


def write_json(path, value):
    with Path(path).open('x') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


class NativeSession:
    def __init__(self, layout, root, *, limit_s=30., sonic_dir=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root/'observed_224').mkdir()
        self.policy = SonicPolicy(sonic_dir or Path(__file__).resolve().parents[1]/'assets/sonic_table4')
        self.episode = G1Episode(layout, limit_s=limit_s)
        self.episode.connect_sonic(self.policy)
        self.stand = reorder_joints(DEFAULT_Q, JOINT_NAMES, self.episode.body_joint_names)
        self.last_reference43 = np.r_[self.stand, self.episode.hand_targets].copy()
        self.commands, self.frames = [], []
        self.initial_blue = []
        self.high_ap = layout.get('setting') == 'high_ap'
        self._closed = False
        self._command_file = (self.root/'issued_commands.jsonl').open('x')
        self._frame_file = (self.root/'observed_frames.jsonl').open('x')
        self._record_frame()

    def _record_frame(self):
        e = self.episode
        if e.physics_steps % 50:
            raise ValueError('Only actual 10Hz physical endpoints enter model history')
        if self.frames and self.frames[-1]['physics_step'] == e.physics_steps:
            return
        path = self.root/'observed_224'/f'frame_{len(self.frames):06d}.png'
        image = e.render()
        if self.high_ap and e.physics_steps <= 1000:
            from .high_bottle import blue_pixels
            self.initial_blue.append(blue_pixels(image))
        Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR).save(path)
        record = {'time_s': float(e.data.time), 'physics_step': e.physics_steps,
                  'rgb_path': str(path.resolve()), 'rgb_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'reference43': self.last_reference43.tolist(),
                  'command_index': len(self.commands)-1 if self.commands else None}
        self.frames.append(record)
        self._frame_file.write(json.dumps(record, allow_nan=False)+'\n')
        self._frame_file.flush()

    def tick(self, reference43, *, root_quat=None, reference_dq=None):
        e = self.episode
        ref = np.asarray(reference43, dtype=float)
        if ref.shape != (43,) or not np.isfinite(ref).all():
            raise ValueError('Native execution requires finite named semantic43')
        if e.done:
            raise RuntimeError('A terminated physical episode cannot execute another action')
        start, first_step = float(e.data.time), e.physics_steps
        e.hand_targets = ref[29:].copy()
        target = e.policy_tick(ref[:29], reference_dq=reference_dq, root_quat=root_quat)
        self.last_reference43 = ref.copy()
        record = {'time_start_s': start, 'time_end_s': float(e.data.time),
                  'physics_step_start': first_step, 'physics_step_end': e.physics_steps,
                  'reference43': ref.tolist(), 'root_reference_wxyz': [1., 0., 0., 0.] if root_quat is None else np.asarray(root_quat).tolist(),
                  'reference_dq29': np.zeros(29).tolist() if reference_dq is None else np.asarray(reference_dq).tolist()}
        if e.view_pitch is not None:
            record['ap_waist_pitch_rad'] = float(e.view_pitch)
        self.commands.append(record)
        self._command_file.write(json.dumps(record, allow_nan=False)+'\n')
        self._command_file.flush()
        if e.physics_steps % 50 == 0:
            self._record_frame()
        return target

    def initialize(self, seconds=2.):
        ref = np.r_[self.stand, self.episode.hand_targets]
        for _ in range(round(seconds*50)):
            if self.episode.done:
                break
            self.tick(ref)

    def observation(self):
        observed = self.episode.observe()
        public = {key: value for key, value in observed.items() if key not in ('rgb', 'depth')}
        # These are actual robot sensors; no object/evaluator identity enters.
        public['proprioception'].update(hand_joint_names=list(self.episode.hand_joint_names),
                  hand_q=self.episode.data.qpos[self.episode.hand_qadr].tolist(),
                  hand_effort_nm=self.episode.data.actuator_force[self.episode.hand_actuators].tolist())
        return observed['rgb'], public

    def observed_history(self):
        e = self.episode
        if e.done or e.physics_steps % 50:
            raise ValueError('World Model Planning needs a live, exactly observed 10Hz anchor')
        anchor = e.physics_steps*.002
        query = np.maximum(0., anchor+np.arange(-60, 1)/10)
        times = np.array([f['time_s'] for f in self.frames])
        indices = np.searchsorted(times, query+1e-8, side='right')-1
        if np.any(indices < 0):
            raise ValueError('Observed history is incomplete')
        chosen = [self.frames[i] for i in indices]
        if not np.allclose([f['time_s'] for f in chosen], query, rtol=0., atol=1e-7):
            raise ValueError('Missing actual RGB endpoints cannot be relabeled as observations')
        frames = []
        for item in chosen:
            with Image.open(item['rgb_path']) as image:
                frames.append(image.convert('RGB').copy())
        return ObservedHistory(frames, np.array([f['reference43'] for f in chosen]), query, anchor)

    def compile_bottle(self, action_id, *, lock=None):
        if self.high_ap and lock is None:
            raise ValueError('High support requires an active RGB-D lock')
        e = self.episode
        observation = e.observe()
        metadata = {}
        q = plan_sweep(e, action_id, observation, metadata=metadata, lock=lock)
        # Pad by real held commands; these ticks are executed if no terminal
        # arrives. They are not duplicate images or invented physics endpoints.
        minimum_ticks = max(200, 5*int(np.ceil(len(q)/5)))
        q = np.vstack([q, np.tile(q[-1], (minimum_ticks-len(q), 1))])
        references = np.c_[q, np.tile(e.hand_targets, (len(q), 1))]
        return {'action_id': action_id, 'reference43': references,
                'interval_end_time_s': float(e.data.time)+np.arange(1, len(q)+1)/50,
                'command_time_semantics': 'end_of_executed_interval',
                'anchor_physics_step': e.physics_steps, 'root_reference_constant_identity': True,
                'metadata': metadata}

    def execute_compiled(self, plan):
        e = self.episode
        if plan['anchor_physics_step'] != e.physics_steps:
            raise ValueError('A candidate compiled before physical motion is stale')
        before = float(e.data.time)
        for ref in plan['reference43']:
            if e.done:
                break
            self.tick(ref)
        if not e.done and e.physics_steps % 50:
            raise RuntimeError('Nonterminal native action did not end on an observed grid point')
        return {'action_id': plan['action_id'], 'execution_status': 'executed',
                'time_start_s': before, 'time_end_s': float(e.data.time),
                'terminal_success': bool(e.result()['task_success'])}

    def close(self):
        if not self._closed:
            self._command_file.close()
            self._frame_file.close()
            write_json(self.root/'physics_evaluator.json', self.episode.result())
            write_json(self.root/'counts.json', {'actual_sonic_encoder_calls': self.policy.encoder_calls,
                       'actual_sonic_decoder_calls': self.policy.decoder_calls, 'issued_commands': len(self.commands),
                       'actual_observed_10hz_frames': len(self.frames)})
            self.episode.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
