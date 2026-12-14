"""Flash camera observation and the Pro policy prompt for box transfer."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from PIL import Image

from .routing import VISION_SYSTEM, validate_visual_observation
from .run import save

CODE_SYSTEM = '''Write a complete feedback policy for physical floor-box pickup, transport,
and released placement on the calibrated table (center x=2.10,y=0; surface z=.42m).
The robot is a floating-base G1 with physical Dex3 fingers, frozen SONIC unloaded
approach and calibrated fixed-sole preparation, measured-contact lifting and loaded gait tools. Original motor
gain arrays/limits are fixed; loaded gait uses contact-constrained inverse dynamics
with robot base/joint and current hand-wrench feedback. Initial clearance uses added
virtual damping. Root/object poses are never teleported. Kneeling is forbidden.
The orange box has nominal depth X=.16m, lateral width Y=.32m, height Z=.24m;
its actual location must come from fresh RGB-D and task_prior documents the dimensions.
Use only the supplied tool API. The perception component is DeepSeek Flash; you are
DeepSeek Pro and receive text observations only. Earlier completed experience is
provided to improve the action program. Failed recipes are not verified skills.
The tool named bend_to_view_box actually performs a supported crouch to look down;
it is not a waist-only bend. A visible box is not necessarily within hand reach.
The prepare_box_hug tool opens the arms and knees and tracks a smooth supported
squat. It checks the current or last-seen RGB-D estimate against its calibrated
reach and measured stance. hug_box then executes the side-palm seating with
extended fingers and cleared thumbs. Preparation uses fixed-sole inverse dynamics;
preloaded lifting blends to measured foot-contact whole-body control. These are
operator-calibrated controls, not prior RSI task successes. SONIC serves unloaded
approach and is not decoded during manipulation or loaded walking.
The user requires standing approach, then exactly ONE prepare_box_hug and ONE hug_box.
Do not insert bend_to_view_box, a preliminary native squat, or standing resets before
hugging. If the box leaves standing view, retain the last sensor estimate and current
robot FK; preparation includes reacquisition. Finish on a failed preparation/hug rather
than adding repeated squat/stand cycles. A post-grasp stand-up lift is allowed.
After hug_box and a fresh Flash observation, require tighten_box_grip preload_completed,
then body_motion(mode=0,hold_s=3), require loaded_lift_verified, and upright_carry().
The loaded rise already straightens the body; upright_carry verifies readiness.
Keep the calibrated side-palm thumb shape; if set_hands is needed, use
finger_curl=0 and thumb_fold=0 (low side-palm finger_curl must be <=.02).
Do not add an untested wrist/waist move to an already verified grasp.
Require upright_carry_verified.
Use a bounded loop of forward_step() while holding: read step_verified and
placement_stance_ready from its receipt. The tool shortens the last loaded step at the
calibrated table. Once placement_stance_ready, call place_box_on_table(), then return
the actual task_complete_verified value. These are prepared controls, not prior task
successes; stop factually if physical feedback rejects any stage.

Return one JSON object with a string field "code", containing standard Python:
def policy(tools):
    ...
Generate actual executable logic for the full task, including observation, recovery,
grasp verification, carrying, lowering, opening, and settling. Do not return a plan
description or just a prerecorded trace. Success is independently measured; merely
returning a success flag does not make the task succeed. Do not invent measurements.
Write a concise candidate now; physical execution will test it. You do not need to
prove or mentally solve every possible grasp before emitting code. Prefer a bounded
trial-and-feedback program over lengthy analysis, with a factual incomplete return
if grasp/placement checks do not pass. Aim for fewer than 120 lines of Python.

Available methods: tools.observe(), tools.verification(), and the documented tool
functions below, called as tools.NAME(named_keyword=value). The original motion
parameter limits apply. tools.observe() returns current camera calibration, RGB-D
target_measurement, proprioception, robot_fk (palms_xyz, root_height_m, ground_support),
last_issued body_joint_targets/hand_targets, verification and flash_visual_observation.
Tool-specific receipts are not copied into observe(): read preparation_verified from
the return of prepare_box_hug(), and bilateral_hug_contact_verified from hug_box().
Read milestones using tools.verification() or observation['verification'], never from
the top level of observe(). Robot root XYZ is robot_fk.ground_support.root_xyz_m.
target_measurement uses visible, pixel_count, bbox, surface_position and surface_bounds;
these describe visible surfaces. The tool reach_box applies the nominal size prior
before its offset_xyz_m. Robot joint limits are provided as API documentation.
All robot lengths are meters and angles radians; world x forward, y left, z up.
tools.verification() reports the same measured milestones as action feedback; historical
contact/lift milestones can remain true after an object drops, so use fresh observation.
An action's ok=True means execution was accepted, not that a grasp or task succeeded.
Rejected tool calls return ok=False and error; code can revise its parameters.

Python subset: one function only, no imports, no nested helpers, no while loops,
no comprehensions, no filesystem/network/simulator access. Use if/else, return,
break/continue, assignments, lists/dicts, indexing and dictionary .get.
For loops must use literal range bounds (at most 32 iterations) or a literal tuple/list
of at most 8 constants; at most two loops may be nested. Numeric constants <=1000.
Builtins: abs,min,max,len,range,float,int,bool,round,sum,all,any. No other attributes
except direct tools method calls and dictionary .get. Avoid f-strings and ** expansion.
The action/observation/physics budgets are upper limits; stop if further progress is unsafe.
Numeric API limits: body_motion height [0.4,0.8], hold_s [0,3]; hold/other seconds [0.1,6];
reach_box gap_m [0.12,0.5] and offset_xyz_m components +/-0.2; move_palms displacement
components +/-0.2; finger_curl [0,1.1], thumb_fold [0,0.724312]; joint_move uses the supplied limits.
World Model Planning is disabled.
'''


class FlashObserver:
    def __init__(self, client):
        self.client, self.cache, self.usage = client, {}, []

    def __call__(self, session, output):
        output = Path(output); output.mkdir(parents=True, exist_ok=False)
        rgb, packet = session.observation()
        path = output / 'robot.jpg'; Image.fromarray(rgb).save(path, quality=95)
        raw = path.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
        cached = digest in self.cache
        if not cached:
            payload = {'model': self.client.model, 'messages': [
                {'role': 'system', 'content': VISION_SYSTEM},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'Observe this current robot-camera frame. Return JSON.'},
                 {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}}]}],
                'thinking': {'type': 'disabled'}, 'max_tokens': 2048,
                'response_format': {'type': 'json_object'}, 'stream': False}
            message, usage = self.client.request(payload, output / 'flash')
            text = (message.get('content') or '').strip()
            if text.startswith('```') and text.endswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            if message.get('tool_calls'):
                raise ValueError('Flash perception must not choose robot actions')
            parsed = validate_visual_observation(json.loads(text))
            self.cache[digest] = {'source_model': self.client.model, 'image_sha256': digest,
                                  'observation': parsed}
            self.usage.append(usage)
        packet = deepcopy(packet)
        packet['flash_visual_observation'] = deepcopy(self.cache[digest])
        save(output / 'public_observation.json', packet)
        save(output / 'perception_provenance.json', {'image_sha256': digest, 'cache_hit': cached,
                                                    'vision_model': self.client.model})
        return packet
