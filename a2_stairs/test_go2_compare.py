import unittest

import numpy as np

from .go2_compare import LEGS, extract_swings, reference_templates, shape_errors


def synthetic():
    t = np.arange(0., 2.8, .002)
    phase = (t + .1) % .8
    air = phase < .28
    # The first swing is left-censored. x/z return during stance.
    u = np.minimum(phase / .28, 1.)
    x = np.where(air, .13 * u, .13 * (.8 - phase) / (.8 - .28))
    z = .08 * np.sin(np.pi * u) + .012 * x
    return t, np.column_stack((x, z)), air


class Go2CompareTests(unittest.TestCase):
    def test_cadence_and_partial_swing_rejection(self):
        t, xz, air = synthetic()
        swings = extract_swings(t, xz, air)
        self.assertEqual(len(swings), 3)
        np.testing.assert_allclose(np.diff([s.peak for s in swings]), .8, atol=.002)
        self.assertTrue(all(abs(s.duration - .28) < .003 for s in swings))

    def test_shape_invariant_to_uniform_scaling_and_translation(self):
        t, xz, air = synthetic()
        reference = extract_swings(t, xz, air)
        moved = extract_swings(t, .66 * xz + [-.7, .89], air)
        for a, b in zip(reference, moved):
            np.testing.assert_allclose(a.curve, b.curve, atol=1e-12)
            self.assertAlmostEqual(.66 * a.width, b.width)
        changed = extract_swings(t, xz * [1., 1.5], air)
        original = reference_templates({leg: reference for leg in LEGS})
        result = shape_errors({leg: changed for leg in LEGS}, original)
        self.assertLess(result['x_rmse'], .01)
        self.assertGreater(result['z_rmse'], .15)
        self.assertAlmostEqual(result['xz_rmse'] ** 2,
                               result['x_rmse'] ** 2 + result['z_rmse'] ** 2)

    def test_counts_and_per_leg_weight(self):
        t, xz, air = synthetic()
        ref = extract_swings(t, xz, air)[0]
        template = {leg: ref.curve for leg in LEGS}
        # Repeating one exact swing in just one leg cannot dilute the other
        # legs' errors. A unit x offset on one of four legs has total RMSE .5.
        trials = {leg: [ref] for leg in LEGS}
        trials['FL'] = [ref] * 10
        template['FR'] = ref.curve + [1., 0.]
        self.assertAlmostEqual(shape_errors(trials, template)['xz_rmse'], .5)

    def test_tread_change_uses_observed_support(self):
        t, xz, air = synthetic()
        surface = np.where(air, -1, 1 + (t > 1.30).astype(int))
        swings = extract_swings(t, xz, air, surface)
        self.assertTrue(all(s.transition == 'same' for s in swings))
        surface = np.where(air, -1, 1 + (t > 1.60).astype(int))
        swings = extract_swings(t, xz, air, surface)
        self.assertEqual([s.transition for s in swings], ['same', 'up', 'same'])


if __name__ == "__main__":
    unittest.main()
