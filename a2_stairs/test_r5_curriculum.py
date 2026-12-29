"""Deterministic independent route coverage and acceptance boundaries."""
from collections import Counter
from dataclasses import asdict
import unittest

from .r5_curriculum import Curriculum, TASKS, UP_AXES
from .r5_tasks import Courses
from .run import make_parser


def migrated():
    legacy = Courses(levels={t: 0 if t == 'up' else 3 for t in TASKS},
                     mastered=['walk','turn','arc','down'],
                     counts=dict.fromkeys(TASKS, 20), steps=dict.fromkeys(TASKS, 4550))
    return Curriculum.from_legacy(asdict(legacy))


def results(course):
    return [dict(task=t, options=o, passed=True, critical=False, fallbacks=0)
            for t, o in course.suite()]


def rows_for(rows, axis):
    return [r for r in rows if r['task'] == 'up' and r['options']['case'] == axis]


class CurriculumTest(unittest.TestCase):
    def test_migration_replay(self):
        c = migrated()
        self.assertEqual(c.levels, dict.fromkeys(TASKS, 3))
        self.assertNotIn('up', c.mastered)
        self.assertEqual(c.steps['up'], 4550)
        c.observe(results(c))
        for _ in range(3):
            c.draw('up', 0)
        saved = asdict(c)
        c.suite()
        self.assertEqual(asdict(c), saved)
        resumed = Curriculum(**saved)
        seen = set()
        for _ in range(100):
            for task in TASKS:
                opts = c.draw(task, 0)
                self.assertEqual(opts, resumed.draw(task, 0))
                if task == 'up':
                    seen.add(opts['case'])
                else:
                    self.assertNotIn('argv', opts)
                    self.assertNotIn('forward', opts)
        self.assertTrue(set(UP_AXES) <= seen)
        self.assertEqual(c.suite(), resumed.suite())

    def test_early_mix_and_weak_route_bonus(self):
        c = migrated()
        def count(n):
            return Counter(c.draw('up', 0)['case'] for _ in range(n))
        early = count(5)
        self.assertTrue(set(UP_AXES) <= early.keys())
        total = early + count(95)
        self.assertEqual([total[k] for k in UP_AXES], [25, 18, 17, 20])
        c.weak.append('up:height')
        self.assertGreater(count(100)['height'], 28)

    def test_every_route_retested_and_distinct_scenarios(self):
        c = migrated()
        parser = make_parser()
        tested = {}
        for _ in range(4):
            jobs, anchors, groups = c._plan()
            self.assertEqual(set(anchors), set(TASKS))
            self.assertLess(len(jobs), 100)
            for (task, axis), indices in groups.items():
                self.assertEqual(len(set(indices)), 10)
                tested[task,axis] = tested.get((task,axis), 0)+1
                if task != 'up':
                    continue
                configs = [parser.parse_args(['--controller','v3','--terrain','scene',
                             '--steps','20',*jobs[i][1]['argv']]) for i in indices]
                self.assertEqual(len(set((r.yaw_deg, r.height_bias, r.map_dx, r.plant_friction)
                                         for r in configs)), 10)
                self.assertTrue(all(r.plant_friction > .35 and abs(r.height_bias)<.02 for r in configs))
                for field in ('height_bias', 'map_dx'):
                    values = [getattr(r, field) for r in configs]
                    if any(values):
                        self.assertEqual(sum(v > 0 for v in values), 5)
                        self.assertEqual(sum(v < 0 for v in values), 5)
            c.observe(results(c))
        self.assertEqual(len(tested), 13)
        self.assertGreaterEqual(min(tested.values()), 2)
        self.assertEqual(c.perturbations['up:combined'], 1)

    def test_thresholds_and_independent_advancement(self):
        c = migrated()
        for _ in range(2):
            rows = results(c)
            for axis, n in [('height', 4), ('map', 2), ('friction', 1)]:
                for r in rows_for(rows, axis)[:n]:
                    r['passed'] = False
            report = c.observe(rows)
        self.assertEqual(c.perturbations['up:friction'], 2)
        self.assertEqual(c.perturbations['up:height'], 1)
        self.assertEqual(c.perturbations['up:map'], 1)
        self.assertEqual(c.perturbations['up:combined'], 0)
        self.assertEqual(c.weak, ['up:height'])
        by_sign = report['up:height']['hits_per_sign_out_of_five']['--height-bias']
        self.assertEqual(by_sign, dict(positive=3, negative=3))

    def test_two_strikes_before_demotion(self):
        c = migrated()
        c.perturbations['up:height'] = 2
        for expected in (2, 1):
            rows = results(c)
            for r in rows_for(rows, 'height')[:6]:
                r['passed'] = False
            c.observe(rows)
            self.assertEqual(c.perturbations['up:height'], expected)

    def test_missing_duplicate_critical_and_failed_anchor(self):
        c = migrated()
        for rows in [results(c)[:-1], results(c)]:
            rows[1] = rows[0]
            with self.assertRaises(ValueError):
                c.observe(rows)
            self.assertEqual(c.rounds, 0)
        for _ in range(2):
            rows = results(c)
            rows_for(rows, 'map')[0]['critical'] = True
            rows_for(rows, 'height')[0]['fallbacks'] = 1
            next(r for r in rows if r['task']=='down')['passed'] = False
            c.observe(rows)
            self.assertNotIn('down', c.mastered)
        self.assertEqual(c.perturbations['up:height'], 1)
        self.assertEqual(c.perturbations['up:map'], 1)
        self.assertEqual(c.perturbations['up:friction'], 2)

    def test_combined_no_stale_mastery_if_upstream_regresses(self):
        c = migrated()
        c.perturbations['up:combined'] = 3
        c.streak['up:combined'] = 1
        c.mastered.append('up:combined')
        c.observe(results(c))
        self.assertNotIn('up:combined', c.mastered)
        self.assertEqual(c.perturbations['up:combined'], 0)
