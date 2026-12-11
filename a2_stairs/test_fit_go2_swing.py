"""Test the measured-foot-arc reconstruction with known support and body motion."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .fit_go2_swing import LEGS, extract


class MeasuredSwingTest(unittest.TestCase):
    def test_removes_trunk_motion_and_recovers_rising_and_level_arcs(self):
        times = np.arange(450) * .002
        feet = np.tile(np.array([[.24, -.15, 0.], [.24, .15, 0.],
                                 [-.24, -.15, 0.], [-.24, .15, 0.]]), (len(times), 1, 1))
        loads = np.full((len(times), 4), 64.)
        for pair, begin, end, rise in [((0, 3), 50, 150, .12), ((1, 2), 220, 360, 0.)]:
            phase = np.clip((times-times[begin]) / (times[end]-times[begin]), 0., 1.)
            loads[begin:end, pair] = 7.
            for leg in pair:
                feet[:, leg, 0] += .15*phase
                feet[:, leg, 2] += rise*phase + .06*np.sin(np.pi*phase)

        yaw = .31
        angles = np.stack([.05*np.sin(3*times), -.25-.15*times, np.full_like(times, yaw)], axis=1)
        trunk = np.stack([.16*times, .02*np.sin(8*times), .32+.06*times], axis=1)
        heading = Rotation.from_euler("z", yaw).as_matrix()
        torso = Rotation.from_euler("xyz", angles).as_matrix()
        body_feet = np.einsum("tji,tlj->tli", torso, (feet - trunk[:, None]) @ heading.T)
        columns = ["relative_header_time_s", *[f"{leg}_body_{a}_m" for leg in LEGS for a in "xyz"],
                   *[f"{leg}_footForce_raw" for leg in LEGS], *[f"imu_{a}_rad" for a in ("roll", "pitch", "yaw")]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.csv"
            np.savetxt(path, np.column_stack([times, body_feet.reshape(len(times), 12), loads, angles]),
                       delimiter=",", header=",".join(columns), comments="")
            curves = extract(path)
        u = np.linspace(0, 1, 6)
        for key, z, duration in [("rising", u+.5*np.sin(np.pi*u), .20),
                                 ("level", np.sin(np.pi*u), .28)]:
            self.assertEqual(curves[key]["count"], 2)
            self.assertAlmostEqual(curves[key]["median_swing_s"], duration)
            np.testing.assert_allclose(curves[key]["knots"], np.column_stack([u, z]), atol=.00051)
