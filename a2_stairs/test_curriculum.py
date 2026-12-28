import json
import random
import unittest
from collections import Counter

from .curriculum import Curriculum, GROUPS, PERCEPTION, SCHEDULE
from .eval_tuning import CASES
from .run import make_parser


def results(*failed):
    return {case: case not in failed for case in CASES}


class CurriculumTest(unittest.TestCase):
    def test_exact_sampling_and_mixed_batches(self):
        rng = random.Random(3)
        levels = [(2, 0), (2, 1), (2, 3), (3, 3)]
        quotas = [[4, 8, 7, 1], [4, 6, 6, 4], [3, 4, 4, 9], [2, 3, 3, 12]]
        for phase, (friction, perception) in enumerate(levels):
            curriculum = Curriculum(friction, perception)
            self.assertEqual(curriculum.phase, phase)
            for block in range(3):
                groups = [curriculum.draw(rng)[0] for _ in range(20)]
                self.assertEqual(Counter(groups), dict(zip(GROUPS, quotas[phase])))
                if not block:
                    self.assertEqual(groups[0], 'combined')
                    self.assertEqual(set(groups[:4]), set(GROUPS))
                for start in range(0, 20, 4):
                    self.assertGreater(len(set(groups[start:start+4])), 1)

    def test_routes_advance_independently_and_regress(self):
        curriculum = Curriculum()
        curriculum.draw(random.Random(5))
        for level in (1, 2, 3):
            curriculum.observe(results('mu0.35', 'combined'))
            self.assertEqual((curriculum.friction, curriculum.perception), (2, level))
            self.assertFalse(curriculum.pending)
        curriculum.observe(results('combined'))
        self.assertEqual(curriculum.phase, 3)
        self.assertFalse(curriculum.completed)
        curriculum.observe(results('height0.01'))
        self.assertEqual((curriculum.friction, curriculum.perception), (3, 0))
        curriculum.observe(results('nominal', 'mu0.45'))
        self.assertEqual((curriculum.friction, curriculum.perception), (1, 0))
        self.assertEqual(curriculum.phase, 0)
        self.assertFalse(curriculum.completed)
        curriculum.observe(results('combined'))
        self.assertEqual((curriculum.friction, curriculum.perception), (2, 1))
        curriculum.observe(results())
        self.assertTrue(curriculum.completed)
        with self.assertRaises(ValueError):
            curriculum.draw(random.Random())

    def test_combined_bounds_and_replay(self):
        rng = random.Random(33)
        parser = make_parser()
        for level in range(4):
            curriculum = Curriculum(level, level)
            seen = set()
            for _ in range(200):
                group, case, argv = curriculum.draw(rng)
                if group != 'combined':
                    seen.add(case)
                    self.assertEqual(argv, CASES[case])
                    continue
                args = parser.parse_args(argv)
                self.assertTrue(args.refine_height)
                self.assertEqual(args.bias_step, 9)
                self.assertIn(args.plant_friction, [.55, .45, .35][:level] or [.575])
                self.assertLessEqual(.005, abs(args.height_bias))
                self.assertLessEqual(abs(args.height_bias), [.005, .01, .02, .02][level])
                self.assertLessEqual(abs(args.map_dx), .02 if level == 3 else 0.)
                self.assertLessEqual(abs(args.yaw_deg), 5. if level == 3 else 0.)
            self.assertIn('nominal', seen)
            self.assertIn('mu0.55', seen)
            self.assertTrue({'height0.01', 'height-0.01'} & seen)
            if level < 2:
                self.assertFalse({'mu0.35', 'map0.02', 'map-0.02'} & seen)

    def test_tiny_negative_map_offset_is_parseable(self):
        curriculum = Curriculum(3, 3)
        rng = random.Random(0)
        for _ in range(67):
            _, _, argv = curriculum.draw(rng)
        self.assertEqual(make_parser().parse_args(argv).map_dx, -.00009)

    def test_sign_pairs_survive_blocks_level_changes_and_resume(self):
        rng = random.Random(0)
        curriculum = Curriculum()
        counts = Counter()
        for _ in range(4):
            for i in range(100):
                group, case, _ = curriculum.draw(rng)
                if group == 'perception':
                    counts[case] += 1
                    for negative, positive in PERCEPTION:
                        self.assertLessEqual(abs(counts[negative] - counts[positive]), 1)
                if i % 20 == 19:
                    curriculum = Curriculum(**json.loads(json.dumps(curriculum.to_dict())))
            curriculum.observe(results('combined'))
        for tier in PERCEPTION:
            for case in tier:
                self.assertGreater(counts[case], 1)

    def test_recovery_mid_block(self):
        self.assertEqual(json.loads(json.dumps(SCHEDULE)), SCHEDULE)
        rng = random.Random(12)
        curriculum = Curriculum()
        for _ in range(7):
            curriculum.draw(rng)
        state = curriculum.to_dict()
        resumed = Curriculum(**json.loads(json.dumps(state)))
        rng2 = random.Random()
        rng2.setstate(rng.getstate())
        for _ in range(42):
            self.assertEqual(curriculum.draw(rng), resumed.draw(rng2))
        self.assertEqual(len(state['pending']), 13)

    def test_reject_incomplete_evaluation_and_bad_state(self):
        with self.assertRaises(ValueError):
            Curriculum().observe({'nominal': True})
        with self.assertRaises(ValueError):
            Curriculum().observe(dict(results(), combined=1))
        with self.assertRaises(ValueError):
            Curriculum(perception=4)
        with self.assertRaises(ValueError):
            Curriculum(first=False, pending=['combined']*2)
