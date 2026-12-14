"""High support with active perception from a fixed torso RGB-D camera."""
from dataclasses import dataclass
import cv2
import numpy as np

from .bottle import measured_bottle_center, NOMINAL_HEIGHT_M
from .reference import interpolate_reference

PITCHES = (0.38, 0.44, 0.49)


def raise_support(layout):
    """Map the original support distribution to 1.31–1.35 m, retaining all other draws."""
    return dict(layout, support_height=1.31 + .25*(layout['support_height']-.92),
                setting='high_ap')


def blue_pixels(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return cv2.countNonZero(cv2.inRange(hsv, (98, 120, 35), (128, 255, 255)))


@dataclass(frozen=True)
class TargetLock:
    samples: tuple

    def center_at(self, now):
        if len(self.samples) != 3:
            raise ValueError('Three RGB-D observations required')
        timestamps = np.array([s['time_s'] for s in self.samples])
        centers = np.array([s['xyz_m'] for s in self.samples])
        if not (0. <= now-timestamps[-1] <= 3. and np.allclose(np.diff(timestamps), .1)):
            raise ValueError('Expired or discontinuous lock')
        if not np.isfinite(centers).all() or np.linalg.norm(np.ptp(centers, axis=0)) > .018:
            raise ValueError('Unstable target position')
        return np.median(centers, axis=0)


def sample(session):
    image, obs = session.observation()
    target = obs['target_measurement']
    prop = obs['proprioception']
    pitch = prop['joint_q'][prop['joint_names'].index('waist_pitch_joint')]
    if pitch > -.25 or not target['visible'] or target['pixel_count'] < 200:
        return None
    x1, y1, x2, y2 = target['bbox']
    if min(x1, y1, image.shape[1]-x2, image.shape[0]-y2) < 4:
        return None
    center = measured_bottle_center(target, obs['camera'])
    # The stand can hide the bottom. Use the visible top and nominal height.
    center[2] = target['surface_bounds'][1][2] - .5*NOMINAL_HEIGHT_M
    return dict(time_s=round(obs['time_s'], 4), pitch_rad=round(pitch, 5),
                pixels=target['pixel_count'], bbox=target['bbox'], xyz_m=center.round(5).tolist())


def observe_high(session, pitch):
    """Lean back, lock in world coordinates and return to a standing strike pose."""
    if pitch not in PITCHES:
        raise ValueError('Unsupported view angle')
    e = session.episode
    index = e.body_joint_names.index('waist_pitch_joint')
    target = session.stand.copy()
    target[index] = -pitch
    samples = []
    lock = None
    record = dict(view_pitch_rad=pitch, start_s=round(float(e.data.time), 4), locked=False)
    try:
        # Sample while moving. Continue the same bend if the first view clips the rim.
        ramp = interpolate_reference(session.stand, target, 1.)
        deeper = target.copy()
        deeper[index] = -max(PITCHES)
        extension = interpolate_reference(target, deeper, .2)
        trajectory = np.vstack([ramp, extension, np.tile(deeper, (30, 1))])
        for tick, q in enumerate(trajectory, start=1):
            if e.done:
                return None, record
            e.view_pitch = float(q[index])
            session.tick(np.r_[q, e.hand_targets])
            if tick < 40 or tick % 5:
                continue
            frame = sample(session)
            if frame is None:
                samples.clear()
            else:
                samples.append(frame)
                if len(samples) >= 3:
                    candidate = TargetLock(tuple(samples[-3:]))
                    try:
                        candidate.center_at(frame['time_s'])
                    except ValueError:
                        continue
                    lock = candidate
                    record.update(locked=True, frames=lock.samples)
                    break
        record['peak_command_rad'] = round(-float(q[index]), 4)
        for q in interpolate_reference(q, session.stand, 1.2):
            if e.done:
                return None, record
            e.view_pitch = float(q[index])
            session.tick(np.r_[q, e.hand_targets])
    finally:
        e.view_pitch = None
    session.initialize(.8)
    record['ready_s'] = round(float(e.data.time), 4)
    return lock, record
