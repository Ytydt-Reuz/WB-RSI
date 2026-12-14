"""Official DeepSeek multimodal tool API; never writes credentials into records."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from .contracts import MAX_THUMB_FOLD_RAD


def tool(name, description, properties, required=()):
    return {'type': 'function', 'function': {'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': properties, 'required': list(required),
                       'additionalProperties': False}}}


NUM = {'type': 'number'}
VEC = {'type': 'array', 'items': NUM, 'minItems': 3, 'maxItems': 3}
TOOLS = [
    tool('observe', 'Acquire fresh robot RGB-D without moving.', {}),
    tool('tighten_box_grip', 'After fresh Flash/RGB-D shows both hands at/near box contact, '
         'move both measured palms toward each other in small horizontal increments, preserving '
         'their current measured orientation and height. step_m is PER HAND, .002..01m '
         '(default .005); steps is 1..3 (default2). Read preload_completed, measured gap '
         'and lateral contact forces. Original motor/IK limits apply; no object attachment. '
         'Visual contact/preload is not stable-grasp verification.',
         {'step_m': {'type':'number','minimum':.002,'maximum':.01},
          'steps': {'type':'integer','minimum':1,'maximum':3}}),
    tool('prepare_box_hug', 'After approaching while standing, open both arms before descent, '
         'coordinate outward knees/hips, then hold the supported squat. '
         'A calibrated fixed-sole inverse-dynamics primitive performs the smooth descent '
         'after SONIC approach walking. It checks current or last-seen RGB-D reach and measured soles. '
         'Read preparation_verified and actual hug_geometry. '
         'This prepares the posture and does not grasp or lift the box. Requires stable standing.', {}),
    tool('hug_box', 'From the verified calibrated open-arm squat, move palms from the sides inward '
         'with extended fingers and cleared thumbs, then check actual force-maintained palm contact. '
         'Read loaded_grasp_ready, full_hand_contact_verified and bilateral_hug_contact_verified; neither tool acceptance nor '
         'a narrowed palm gap proves a grasp or lift. In a single-descent trial, finish on failure '
         'rather than inserting another stand/squat approach cycle.', {}),
    tool('upright_carry', 'After loaded body_motion(mode=0) reports loaded_lift_verified, verify '
         'upright standing and palm support, straightening further only if needed. '
         'Uses measured-contact whole-body control. '
         'Read upright_carry_verified before loaded forward_step. No object attachment or base override.', {}),
    tool('place_box_on_table', 'At the calibrated table, use current RGB-D to align and gently lower the held box, '
         'then unload palm pressure and separate hands. Requires verified current full-palm holding and '
         'a sufficiently close stable stance. Read released_and_settled_verified; only the original physics '
         'evaluator proves completed placement.', {}),
    tool('forward_step', 'Advance one short forward gait cycle, then stop in double support. '
         'Unloaded approach uses frozen SONIC slowWalk and native idle (~.2m). '
         'After upright_carry_verified, loaded transport uses a separate slow contact-constrained '
         'whole-body alternating-foot gait (~.12m), with robot base/joint and measured hand-force feedback '
         'through the original bounded joint actuators. '
         'Requires standing with both feet on the floor; stand up before calling from a squat. '
         'Read actual_forward_m and step_verified, reacquire the box and repeat if needed. '
         'Measured footfalls and stable stopping determine step verification; it does not verify a box grasp.', {}),
    tool('bend_to_view_box', 'Lower the body and lean down through frozen SONIC to view a nearby floor box '
         'after approach. Useful when the box drops below the standing camera view. '
         'Keeps arm/finger references and checks current RGB-D visibility and stable double support; '
         'may make a bounded waist adjustment if visibility is insufficient. '
         'No object truth or camera-mount changes. Use view_verified and fresh target_measurement; '
         'this viewing posture is not proof of a grasp or guaranteed floor-level hand reach.', {}),
    tool('body_motion', 'Unloaded body motions use frozen SONIC; after calibrated hug/preload, mode0 uses '
         'the coordinated whole-body loaded rise, including upright standing. Require loaded_lift_verified '
         'then upright_carry_verified before carrying. '
         '0 idle/stand, 4 feet-supported squat (height .4-.8m; .4m is the deep-squat target '
         'with bounded robot-only leg-reference tracking compensation), '
         'Use forward_step for forward walking. Mode name does not verify a grasp. '
         'Kneeling is forbidden. Set preserve_arms true to retain issued arm pose while changing body posture.',
         {'mode': {'type': 'integer', 'enum': [0, 4]}, 'height': NUM,
          'hold_s': NUM, 'preserve_arms': {'type': 'boolean'}}, ['mode']),
    tool('reach_box', 'Move both palms toward the currently RGB-D-measured box. '
         'gap_m is lateral palm separation (not box width), offset_xyz_m offsets the '
         'RGB-D box center estimated with the nominal size prior, in world x-forward/y-left/z-up meters. '
         'Requires current visibility; no exact object state is used. '
         'Default gap .24m, offset zero, seconds 3; use staging before a tight pinch.',
         {'gap_m': NUM, 'offset_xyz_m': VEC, 'seconds': NUM, 'palm_roll_rad': NUM}),
    tool('move_palms', 'Move current measured robot palms by an XYZ displacement in meters. '
         'delta applies to both, left_delta/right_delta override separately. '
         'Each component must be <=.2m in magnitude. Uses robot-only arm IK and the current bounded body controller.',
         {'delta': VEC, 'left_delta': VEC, 'right_delta': VEC, 'seconds': NUM}),
    tool('set_hands', 'Command physical Dex3 fingers through original actuators. '
         'Positive finger_curl and thumb_fold magnitudes, zero opens; original joint limits apply. '
         'After calibrated side-palm seating, zero preserves its cleared-thumb shape; '
         'finger_curl must be <=.02 and thumb_fold=0. Release by separating palms. '
         'Closing fingers is not grasp proof.',
         {'finger_curl': NUM, 'thumb_fold': {'type':'number','minimum':0.,'maximum':MAX_THUMB_FOLD_RAD}, 'seconds': NUM}),
    tool('joint_move', 'Smoothly adjust named body-joint reference targets (absolute radians) '
         'through the current bounded body controller, for active viewing or reference corrections. '
         'Use last_issued for command continuity; no direct motor/achieved-state override.',
         {'joints': {'type': 'object', 'additionalProperties': NUM}, 'seconds': NUM}, ['joints']),
    tool('hold', 'Physically hold current references, e.g. check a grasp or allow released box to settle. '
         'seconds must be .1..6; each second consumes actual physics budget.', {'seconds': NUM}, ['seconds']),
    tool('execute_skill', 'Execute a previously physically verified reusable action program '
         'listed in the episode context. Failed recipes are experience, not verified skills.',
         {'skill_id': {'type': 'string'}}, ['skill_id']),
    tool('finish', 'End this attempt with a factual reason. Simulator verification, not this statement, '
         'determines success.', {'reason': {'type': 'string'}}, ['reason']),
]


def redact_images(value):
    if isinstance(value, dict):
        return {k: redact_images(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_images(v) for v in value]
    if isinstance(value, str) and value.startswith('data:image/'):
        return '[image bytes retained separately; data-url-sha256=' + hashlib.sha256(value.encode()).hexdigest() + ']'
    return value


class DeepSeekClient:
    def __init__(self, *, base_url='https://api.deepseek.com', model='deepseek-flash', max_tokens=4096):
        self.key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
        if not self.key:
            raise ValueError('Set DEEPSEEK_API_KEY before running a DeepSeek-backed episode')
        self.base_url, self.model, self.max_tokens = base_url.rstrip('/'), model, max_tokens
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})) if urlsplit(base_url).hostname in ('127.0.0.1', 'localhost', '::1') else urllib.request.build_opener()

    def decide(self, messages, directory):
        payload = {'model': self.model, 'messages': deepcopy(messages), 'tools': TOOLS,
                   'tool_choice': 'auto', 'parallel_tool_calls': False,
                   'thinking': {'type': 'enabled'}, 'reasoning_effort': 'high',
                   'max_tokens': self.max_tokens, 'stream': False}
        return self.request(payload, directory)

    def request(self, payload, directory):
        """Shared logged transport for vision-only and tool-decision requests."""
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
        (directory / 'request.json').write_text(json.dumps(redact_images(payload), ensure_ascii=False, indent=2) + '\n')
        started = time.monotonic()
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        error = None
        for attempt in range(2):
            request = urllib.request.Request(self.base_url + '/chat/completions', data=body,
                headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'})
            try:
                with self.opener.open(request, timeout=90) as response:
                    data = json.load(response)
                error = None
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors='replace').replace(self.key, '[redacted]')[:1500]
                error = {'http_status': exc.code, 'detail': detail, 'request_attempt': attempt + 1}
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                error = {'error_type': type(exc).__name__, 'request_attempt': attempt + 1}
            if attempt == 0:
                time.sleep(2)
        if error:
            (directory / 'error.json').write_text(json.dumps(error, indent=2) + '\n')
            raise RuntimeError('DeepSeek API request failed; see sanitized error.json')
        encoded = json.dumps(data, ensure_ascii=False, indent=2).replace(self.key, '[redacted]')
        (directory / 'response.json').write_text(encoded + '\n')
        usage = {**(data.get('usage') or {}), 'latency_s': time.monotonic() - started,
                 'response_model': data.get('model'), 'request_attempts': attempt + 1,
                 'finish_reason': data['choices'][0].get('finish_reason')}
        (directory / 'usage.json').write_text(json.dumps(usage, indent=2) + '\n')
        return json.loads(encoded)['choices'][0]['message'], usage
