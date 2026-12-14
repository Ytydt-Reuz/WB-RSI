"""Near-floor active viewing from robot feedback and current RGB-D only."""
import numpy as np

VIEW_VERSION = 'sonic_bend_box_view_v1'
VIEW_HEIGHT_M = .50
VIEW_HOLD_S = 2.


def measured_view_quality(target, image_shape):
    height, width = image_shape[:2]
    bbox = target.get('bbox')
    inside = bool(isinstance(bbox, list) and len(bbox) == 4 and
                  8 <= bbox[0] < bbox[2] <= width - 8 and
                  8 <= bbox[1] < bbox[3] <= height - 8)
    visible = bool(target.get('visible', False))
    pixels = int(target.get('pixel_count', 0))
    return {'target_visible': visible, 'target_pixel_count': pixels,
            'target_mask_bbox': bbox, 'target_mask_inside_image': inside,
            'measurement_source': target.get('source'),
            'view_usable': bool(visible and pixels >= 256 and inside and
                                target.get('source') == 'current_rgb_depth')}


def camera_down_deg(packet):
    forward = -np.asarray(packet['camera']['rotation'])[:, 2]
    return float(np.degrees(np.arctan2(-forward[2], np.linalg.norm(forward[:2]))))


def bend_view_program(session, before_packet):
    """Robot motion recipe; there is no simulator object/world inspection here."""
    actions = []

    def act(name, parameters):
        result = session.execute(name, parameters)
        actions.append({'name': name, 'parameters': parameters, 'result': result})
        return result

    if before_packet['robot_fk']['root_height_m'] > .60:
        act('body_motion', {'mode': 4, 'height': VIEW_HEIGHT_M,
                            'hold_s': VIEW_HOLD_S, 'preserve_arms': True})
    rgb, packet = session.observation()
    quality = measured_view_quality(packet['target_measurement'], rgb.shape)
    stopped = actions[-1]['result']['episode_done'] if actions else False
    if not quality['view_usable'] and not stopped:
        result = act('joint_move', {'joints': {'waist_pitch_joint': .50}, 'seconds': 2.})
        if not result['episode_done']:
            act('hold', {'seconds': 1.})
        rgb, packet = session.observation()
        quality = measured_view_quality(packet['target_measurement'], rgb.shape)
    return rgb, packet, quality, actions
