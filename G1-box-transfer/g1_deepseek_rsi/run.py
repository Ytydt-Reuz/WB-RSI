"""Result serialization and the box-transfer failure labels."""
from pathlib import Path
import json

from .contracts import verified_requested_task


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def failure_reason(session, stop_reason):
    m = session.milestones()
    if m['posture_violation']:
        return 'forbidden_nonfoot_floor_support'
    if m['fall']:
        return 'robot_fell_before_verified_placement'
    if m['invalid_physics']:
        return 'invalid_physics'
    if verified_requested_task(m):return None
    if m['task_complete_verified']:
        return 'released_placement_without_required_upright_loaded_transport'
    if not m['bilateral_contact_observed']:
        return 'no_verified_bilateral_hand_contact; ' + stop_reason
    if not m['lift_8cm_observed']:
        return 'contact_without_whole_box_8cm_lift; ' + stop_reason
    if not m['grasp_held_2s_verified']:
        return 'lift_without_stable_two_second_grasp; ' + stop_reason
    return 'verified_grasp_but_no_completed_released_placement; ' + stop_reason
