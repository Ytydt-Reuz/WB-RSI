import unittest
from unittest.mock import Mock
import numpy as np

from bottle_geometry import locate_upright, locate_visible_body
from bottle_task import Candidate, Measurement, choose, lock_three, run_task


def lock(offset=0, x=0.38):
    return lock_three(
        [
            Measurement(
                offset + i,
                offset + i * 0.1,
                np.array([x, 0.05, 1.17]),
                1.07,
                0.20,
                (280, 32, 350, 224),
                0.93,
            )
            for i in range(3)
        ]
    )


def options():
    return {
        name: Candidate(name, "left", tuple(f"joint{i}" for i in range(32)), (np.zeros((5, 32)),))
        for name in ("sweep_side", "sweep_high")
    }


class TaskTest(unittest.TestCase):
    def invoke(self, site):
        return run_task(site, enable_motion=True, log=Mock())

    def test_no_implicit_motion(self):
        site = Mock()
        with self.assertRaises(PermissionError):
            run_task(site)
        site.begin.assert_not_called()

    def test_retry_view_once(self):
        site = Mock()
        site.locate.side_effect = [None, lock(), lock(4)]
        site.plan.return_value = options()
        site.verify.return_value = "unconfirmed"
        result = self.invoke(site)
        self.assertEqual(result["outcome"], "unconfirmed")
        self.assertEqual(result["view"], "second_view")
        site.execute.assert_called_once()
        site.return_to_stand.assert_called_once()

    def test_no_lock(self):
        site = Mock()
        site.locate.return_value = None
        self.assertFalse(self.invoke(site)["executed"])
        site.execute.assert_not_called()
        site.return_to_stand.assert_called_once()

    def test_observer_moves_then_geometry_can_request_another_view(self):
        site = Mock()
        site.locate.side_effect = [None, lock(), lock(4)]
        site.plan.return_value = options()
        site.verify.return_value = "unconfirmed"
        observer = Mock(side_effect=["first_choice", "another_choice"])
        result = run_task(site, enable_motion=True, observe=observer, log=Mock())
        self.assertEqual([c.args for c in observer.call_args_list], [(None,), ("no_lock",)])
        self.assertEqual(result["view"], "another_choice")
        site.look.assert_called_once_with("another_choice")  # post-action inspection
        site.execute.assert_called_once()

    def test_observer_stop_never_falls_through_to_fixed_views(self):
        site = Mock()
        result = run_task(site, enable_motion=True, observe=lambda reason: None, log=Mock())
        self.assertFalse(result["executed"])
        site.look.assert_not_called()
        site.locate.assert_not_called()
        site.execute.assert_not_called()
        site.return_to_stand.assert_called_once()

    def test_stale_or_changed(self):
        site = Mock()
        site.plan.return_value = options()
        site.locate.side_effect = [lock(), lock(), lock(), lock(4, 0.51)]
        self.assertFalse(self.invoke(site)["executed"])
        site.execute.assert_not_called()

    def test_missing_receipt(self):
        site = Mock()
        site.locate.side_effect = [lock(), lock(4)]
        site.plan.return_value = options()
        site.execute.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.invoke(site)
        site.execute.assert_called_once()
        site.verify.assert_not_called()
        site.hold.assert_called_once()

    def test_world_model(self):
        c = options()

        def predict(**kw):
            kw["candidates"]["sweep_side"].references[0][:] = 1
            return {"sweep_high": 0.95, "sweep_side": 0.82}

        self.assertEqual(choose(c, lock(), predict)[0], "sweep_high")
        self.assertEqual(c["sweep_side"].references[0].sum(), 0)
        self.assertEqual(choose(c, lock(), lambda **kw: {})[1], "unsupported_prediction")
        with self.assertRaises(ValueError):
            choose(c, lock(), lambda **kw: {"sweep_high": float("nan"), "sweep_side": 0})

    def test_depth_and_border(self):
        # A calibrated horizontal support. No depth is available through the object.
        intr = [600, 600, 320, 240]
        p = np.array([0.0, 0.0, 1.2])
        R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        yy = np.indices((480, 640))[0]
        z = np.where(yy > 240, 60.0 / np.maximum(1.0, yy - 240), 0.0)
        z[140:340, 290:350] = 0

        def find(box):
            return locate_upright(box, 0.9, z, intr, p, R, 1, 1.0)

        box = [290, 140, 350, 340]
        m = find(box)
        self.assertIsNotNone(m)
        np.testing.assert_allclose(m.center, [0.60, 0.0, 1.2], atol=0.001)
        self.assertIsNone(find([290, 0, 350, 340]))
        z[:] = 0
        self.assertIsNone(find(box))

    def test_distinct_measurements(self):
        frames = lock().observations
        self.assertIsNone(lock_three(frames[:2]))
        self.assertIsNone(lock_three((frames[0], frames[0], frames[2])))
        self.assertIsNone(lock_three((*frames[:2], lock(4, 0.60).observations[0])))

    def test_visible_body_uses_the_support_and_measured_radius(self):
        # A 60 mm wide footprint with its nearest rim at 0.60 m.
        yy, xx = np.indices((480, 640))
        depth = np.where(yy > 240, 60.0 / np.maximum(1.0, yy - 240), 0.0)
        depth[(xx >= 290) & (xx <= 350) & (yy <= 340)] = 0.0
        p = np.array([0.0, 0.0, 1.2])
        R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

        def estimate(z, box=(290, 0, 350, 340)):
            return locate_visible_body(box, 0.8, z, [600, 600, 320, 240], p, R, 15, 10.0)

        m, reason = estimate(depth)
        self.assertEqual(reason, "visible_body")
        self.assertTrue(m.top_clipped)
        self.assertAlmostEqual(m.base_z, 1.10)
        self.assertAlmostEqual(m.center[0], 0.63)
        self.assertAlmostEqual(m.height, 0.352)
        # Do not infer any extra height beyond the image.
        np.testing.assert_allclose(estimate(depth, (290, -6, 350, 340))[0].center, m.center)
        self.assertFalse(estimate(depth, (290, 140, 350, 340))[0].top_clipped)
        self.assertIsNone(estimate(depth, (0, 0, 60, 340))[0])
        self.assertIsNone(estimate(depth, (290, 0, 350, 479))[0])
        self.assertIsNone(estimate(depth, (290, 0, 350, 70))[0])
        self.assertIsNone(estimate(np.zeros_like(depth))[0])
        self.assertIsNone(estimate(np.where(xx > 320, 0.0, depth))[0])
        self.assertIsNone(estimate(np.where(xx > 320, depth * 1.5, depth))[0])
        self.assertIsNone(estimate(np.full_like(depth, 0.6))[0])

    def test_distinct_frame_ids_needed_for_recheck(self):
        site = Mock()
        site.plan.return_value = options()
        from dataclasses import replace

        repeated = lock_three([replace(m, time_s=m.time_s + 2) for m in lock().observations])
        site.locate.side_effect = [lock(), repeated, None]
        self.assertFalse(self.invoke(site)["executed"])
        site.execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
