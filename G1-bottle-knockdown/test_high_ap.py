"""Contract tests for the high support setting, independent of SONIC assets."""
import unittest
from unittest.mock import Mock

import numpy as np

from evolve import DEFAULT_POLICY, FORMAL_SEED, layouts_for, validate_policy
from g1_table4.execution import NativeSession
from g1_table4.high_bottle import TargetLock, sample


class HighSupportTests(unittest.TestCase):
    def test_only_elevation_changes(self):
        for original, raised in zip(layouts_for(FORMAL_SEED, False),
                                    layouts_for(FORMAL_SEED, True), strict=True):
            self.assertLess(original['support_height'], raised['support_height'])
            self.assertTrue(1.31 <= raised['support_height'] <= 1.35)
            self.assertEqual(original, {k: raised[k] if k != 'support_height' else v
                                        for k, v in original.items()})

    def test_no_sweep_without_lock(self):
        session = Mock(high_ap=True)
        with self.assertRaises(ValueError):
            NativeSession.compile_bottle(session, 'sweep_side')
        session.execute_compiled.assert_not_called()

    def test_lock_stability_and_expiry(self):
        frames = [dict(time_s=t, xyz_m=[.4, .1, 1.42]) for t in (2.8, 2.9, 3.)]
        np.testing.assert_allclose(TargetLock(tuple(frames)).center_at(5.), [.4, .1, 1.42])
        for bad in (frames[:2], frames[::-1], frames[:2] + [dict(frames[2], time_s=3.1)],
                    frames[:2] + [dict(frames[2], xyz_m=[.4, .14, 1.42])]):
            with self.assertRaises(ValueError):
                TargetLock(tuple(bad)).center_at(5.)
        with self.assertRaises(ValueError):
            TargetLock(tuple(frames)).center_at(6.01)

    def test_unusable_observations(self):
        for pitch, pixels, top in [(0., 1000, 20), (-.4, 199, 20), (-.4, 1200, 0)]:
            session = Mock()
            session.observation.return_value = (np.zeros((480, 640, 3)), {
                'target_measurement': dict(visible=True, pixel_count=pixels, bbox=[150, top, 200, 90]),
                'proprioception': dict(joint_names=['waist_pitch_joint'], joint_q=[pitch])})
            self.assertIsNone(sample(session))

    def test_policy_is_setting_specific(self):
        valid = dict(DEFAULT_POLICY, view_pitch_rad=.49)
        self.assertEqual(validate_policy(valid, high=True), valid)
        with self.assertRaises(ValueError):
            validate_policy(valid)
        for bad in (DEFAULT_POLICY, dict(valid, view_pitch_rad=.7)):
            with self.assertRaises(ValueError):
                validate_policy(bad, high=True)


if __name__ == '__main__':
    unittest.main()
