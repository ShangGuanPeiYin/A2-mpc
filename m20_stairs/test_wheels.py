"""Wheel use is checked on the dynamic plant, independently of animation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .flat import FlatPlan, route, simulate, metrics
from .run import simulate as climb
from .model import nominal_hubs


class WheelTests(unittest.TestCase):
    def test_mode_selection(self):
        self.assertTrue(FlatPlan(route(["turn"], yaw_rate=-0.4)).differential)
        self.assertFalse(FlatPlan(route(["front"])).differential)
        self.assertFalse(FlatPlan(route(["turn"], yaw_rate=0.4), "step").roll)
        self.assertFalse(FlatPlan(route(["left"], yaw_rate=0.4)).roll)
        with self.assertRaisesRegex(ValueError, "lateral"):
            FlatPlan(route(["left"]), "differential")
        with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "ascent"):
            climb(3, Path(folder), 30, down=True, hybrid=True)

    def test_full_wheelbase_references(self):
        home = nominal_hubs((0, 0, 0.48))
        for direction in ("turn", "front", "back"):
            plan = FlatPlan(route([direction], yaw_rate=0.4), drive="differential")
            np.testing.assert_allclose(plan.feet[0], home)
            for t in (0.6, 1.8, 3.6):
                hubs, stance, _, _, center, _ = plan.sample(t)
                self.assertTrue(stance.all())
                # Rigid rotation must preserve all six hub separations.
                delta = hubs - center
                np.testing.assert_allclose(
                    delta @ delta.T, (home - [0, 0, 0.48]) @ (home - [0, 0, 0.48]).T
                )

    def test_differential(self):
        for direction, rate in (("turn", 0.4), ("front", -0.4)):
            cmds = route([direction], strides=5, yaw_rate=rate)
            plan = FlatPlan(cmds)
            self.assertTrue(plan.sample(0.72)[1].all())
            result = metrics(simulate(cmds))
            # Both measured axle spacings must remain near the 628 mm stance.
            self.assertGreater(result["min_wheelbase_m"], 0.61)
            self.assertLess(result["max_wheelbase_m"], 0.65)
            self.assertGreater(result["min_track_m"], 0.44)
            self.assertAlmostEqual(result["end_yaw_deg"], np.degrees(1.5 * rate), delta=1)
            self.assertLess(result["max_tilt_deg"], 3)
            self.assertLess(result["stop_yaw_rate"], 0.03)
            angles = np.array(result["wheel_rad"])
            if direction == "turn":
                self.assertTrue(np.all(angles[::2] > 0) and np.all(angles[1::2] < 0))
                self.assertLess(result["end_error_mm"], 40)
            else:
                self.assertTrue(np.all(angles[::2] < angles[1::2]))
                self.assertGreater(result["x_m"], 0.2)

    def test_loaded_wheels_on_treads(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            self.assertTrue(climb(3, out, 50.0, rise=[0.15, 0.22, 0.16], solid=True, hybrid=True))
            result = json.loads((out / "summary.json").read_text())
            self.assertGreater(result["verified_transfers"], 0)
            self.assertGreaterEqual(result["platform_forward_m"], 0.8)
            with np.load(out / "wheels.npz") as rec:
                on_stairs = (rec["surface"] > 0) & (rec["surface"] <= 3)
                active = on_stairs & (rec["load"] > 5) & (rec["target"] < -0.05)
                driving = (rec["torque"] < 0) & (rec["speed"] < -0.05)
                self.assertTrue(((active & driving).sum(axis=0) > 10).all())
                for sid in (0, 4):
                    rolling = (rec["surface"] == sid) & (rec["speed"] < -1)
                    self.assertGreater(rolling.all(axis=1).sum(), 100)
