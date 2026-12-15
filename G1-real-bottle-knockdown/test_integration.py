"""Exercise the public G1 ports using the recorded locks, with no network or controller."""

from dataclasses import replace
import json
import unittest
from unittest.mock import Mock

import numpy as np

from bottle_task import Candidate, run_task
from integration import ActiveSearch, BottleCamera, Ports
from replay import EVIDENCE, frames, replay
from skills import plan_sweeps, sweeps


def compile_stub(sweep):
    names = tuple(f"field_{i}" for i in range(32))
    return Candidate(sweep.name, sweep.arm, names, (np.zeros((5, 32)),))


def stream(packets):
    return BottleCamera(iter(packets).__next__)


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        record = json.loads((EVIDENCE / "demo.json").read_text(encoding="utf-8"))
        cls.samples = list(frames(record))
        cls.target = stream(cls.samples).locate()

    def packet(self, index, *, visible=False):
        frame = self.samples[0]
        return replace(frame, frame=index, time_s=index / 30, boxes=frame.boxes if visible else ())

    def test_hardware_replay(self):
        result = replay()
        self.assertEqual(result["frame_ids"], [[3456, 3463, 3470], [3485, 3492, 3499]])
        self.assertTrue(result["top_clipped"])
        self.assertAlmostEqual(result["center_shift_mm"], 1.219, places=3)
        self.assertEqual(result["recorded"]["outcome"], "unconfirmed")

    def test_ambiguous_or_missing_frame_breaks_the_window(self):
        rows = [self.packet(i, visible=True) for i in range(1, 8)]
        rows[2] = replace(rows[2], boxes=rows[2].boxes * 2)
        rows[5] = self.packet(6)
        self.assertIsNone(stream(rows).locate())

    def test_duplicate_or_stale_frame(self):
        a, b = self.samples[:2]
        for replacement in (replace(b, frame=a.frame), replace(b, time_s=a.time_s)):
            with self.assertRaises(ValueError):
                stream([a, replacement]).locate()

    def test_invalid_camera_pose_and_grid(self):
        for kwargs in (
            dict(frame=-1),
            dict(boxes=(((700, 200, 800, 300), 0.9),)),
            dict(rotation=-np.eye(3)),
            dict(origin_m=np.zeros(4)),
            dict(depth_m=np.zeros((1, 2), dtype=np.uint16)),
            dict(rgb=np.zeros((40, 40, 3), dtype=np.uint8)),
        ):
            with self.assertRaises(ValueError):
                replace(self.samples[0], **kwargs)

    def test_sweep_order_and_compiler(self):
        for center, arm in [(-0.03, "left"), (0.03, "right")]:
            side, high = sweeps(self.target, center)
            self.assertEqual(side.arm, arm)
            self.assertGreater(high.align[2], side.align[2])
            self.assertEqual(np.all(np.diff(side.sweep[:, 1]) < 0), arm == "left")
            self.assertAlmostEqual(side.sweep[2, 1], self.target.center[1])
        compiler = Mock(side_effect=[None, compile_stub(high)])
        options = plan_sweeps(self.target, 0.03, compiler)
        self.assertEqual(list(options), ["sweep_high"])
        self.assertEqual(compiler.call_count, 2)
        self.assertEqual(list(plan_sweeps(self.target, 0.03, compile_stub)), ["sweep_side"])

    def test_invalid_compilation(self):
        for block in (np.zeros((1, 31)), np.full((1, 32), np.nan), np.zeros((0, 32))):
            with self.assertRaises(ValueError):
                replace(compile_stub(next(sweeps(self.target, 0.0))), references=(block,))
        with self.assertRaises(ValueError):
            plan_sweeps(
                self.target, 0.0, lambda sweep: replace(compile_stub(sweep), skill="unknown")
            )

    def test_observation_and_world_model_in_one_round(self):
        look, execute, hold = Mock(), Mock(), Mock()
        # A scripted view choice is followed by six real measurements and ten empty frames.
        before = [self.packet(1), self.packet(2, visible=True)]
        after = [self.packet(i) for i in range(4000, 4010)]
        camera = stream(before + self.samples + after)
        plan = lambda lock: plan_sweeps(lock, -0.03, compile_stub, alternatives=True)
        site = Ports(camera, Mock(), look, plan, execute, Mock(), hold)
        select = Mock(side_effect=["look_up", "look_up"])
        observe = ActiveSearch(site, lambda: {"look_up": {}}, select)
        predictor = Mock(return_value={"sweep_high": 0.9, "sweep_side": 0.5})
        result = run_task(
            site, enable_motion=True, observe=observe, world_model=predictor, log=Mock()
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["outcome"], "unconfirmed")
        self.assertEqual(result["selection"], "world_model")
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(execute.call_args.args[0].skill, "sweep_high")
        self.assertEqual(execute.call_args.args[1].observations[0].frame, 3485)
        self.assertEqual(predictor.call_args.kwargs["hz"], 50)
        self.assertEqual([call.args[0] for call in look.call_args_list], ["look_up", "look_up"])
        self.assertEqual(select.call_count, 2)
        hold.assert_not_called()

    def test_view_selection_stays_local(self):
        site = Mock(camera=stream([self.packet(1)]))

        def invalid(frame, current, choices, failure):
            choices["invented"] = {}
            return "invented"

        with self.assertRaises(ValueError):
            ActiveSearch(site, lambda: {"look_up": {}}, invalid)(None)
        site.look.assert_not_called()

    def test_search_stops_after_rejected_view(self):
        site = Mock(camera=stream([self.packet(1), self.packet(2)]))
        select = Mock(return_value="look_up")
        search = ActiveSearch(site, lambda: {"look_up": {}}, select, max_moves=1)
        self.assertEqual(search(None), "look_up")
        self.assertIsNone(search("no_lock"))
        site.look.assert_called_once_with("look_up")

    def test_verification_uses_three_observations(self):
        before = self.target
        self.assertEqual(stream(self.samples).inspect(before), "still_on_support")
        # Synthetic evidence below the support, with an optical y axis pointing down.
        below = replace(
            self.samples[0],
            origin_m=np.array([0.0, 0.0, 1.1]),
            rotation=np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            depth_m=np.full((480, 640), 0.56),
            boxes=(((285, 416, 355, 450), 0.9),),
        )
        rows = [replace(below, frame=i, time_s=i / 30) for i in range(5)]
        self.assertEqual(stream(rows).inspect(before), "observed_below_support")
        rows[3] = self.packet(3)
        self.assertEqual(stream(rows).inspect(before), "unconfirmed")


if __name__ == "__main__":
    unittest.main()
