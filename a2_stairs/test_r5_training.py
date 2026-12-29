"""Task coverage, progress sign, and resumable sampling invariants."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .eval_tuning import CASES
from .r5_reward import score
from .r5_tasks import Courses, TASKS

try:
    import torch
except ModuleNotFoundError:
    torch = None


class CourseTest(unittest.TestCase):
    def test_levels_and_replay(self):
        course = Courses()
        self.assertEqual(course.draw('up', 0)['case'], 'mixed')
        for _ in range(3):
            course.observe({t: t != 'up' for t in TASKS})
        self.assertEqual(course.levels['up'], 0)
        self.assertEqual(course.levels['walk'], 3)
        resumed = Courses(**asdict(course))
        for _ in range(24):
            for task in TASKS:
                opts = course.draw(task, 5)
                self.assertEqual(opts, resumed.draw(task, 5))
                self.assertNotIn('forward', opts)
        course.observe({t: t != 'turn' for t in TASKS})
        self.assertEqual(course.levels['turn'], 2)
        self.assertEqual(course.levels['down'], 3)

    def test_progress_and_terminal(self):
        n = 51
        motion = dict(time=np.arange(1, n+1)*.002, vel=np.zeros((n,18)),
                      pose=np.zeros((n,7)), target=np.zeros((n,3)), cmd=np.zeros((n,6)),
                      stance=np.ones((n,4), bool), loads=np.ones((n,4)),
                      force=np.full((n,4),40.), tau=np.zeros((n,12)))
        motion['pose'][:,3] = 1.
        tuning = dict(alpha=np.ones((2,5)), base_rot=np.tile(np.eye(3), (n,1,1)), slip_speed=np.zeros(n))
        for task, index in [('turn',5), ('walk',1), ('down',0), ('arc',5), ('up',0)]:
            motion['cmd'][:] = 0.
            motion['cmd'][:,index] = -.2 if task != 'up' else .2
            for sign in (-1,1):
                motion['vel'][:,:6] = sign*motion['cmd']
                result = score(task, motion, tuning, dict(success=True, policy_pass=True))
                terms = dict(zip(result['names'], result['terms'].T))
                self.assertGreater(sign*terms['progress'].sum(), 0.)
                np.testing.assert_array_equal(terms['terminal'], [0., 5.])
                self.assertEqual(len(result['rewards']), 2)


@unittest.skipIf(torch is None, 'optional torch unavailable')
class TrainerTest(unittest.TestCase):
    def test_quota_and_audit(self):
        from .train_r5 import allocation, suite
        steps = dict.fromkeys(TASKS, 220)
        steps['down'] = 290
        self.assertEqual(allocation(steps, 220, 1)['down'], 150)
        tasks = suite(Courses(), audit=True)
        self.assertEqual({o['case'] for t,o in tasks if t=='up'}, set(CASES))
        self.assertTrue(any(t=='down' and o.get('auto') for t,o in tasks))

    def test_audit_never_consumes_pending_gate(self):
        from .train_r5 import Training
        from .r5_ppo import read_checkpoint
        with tempfile.TemporaryDirectory() as root:
            args = Mock(out=Path(root), init_r4=None, resume=None, seed=0,
                        eval_every=5, steps_per_task=200, disk_mb=8192, audit=True)
            trainer = Training(args)
            trainer.initialize()
            trainer.pending = True
            trainer.save()
            pool = Mock()
            pool.map.side_effect = lambda fn,jobs,**kw: [
                (dict(task=j.task, passed=True, fallbacks=0, steps=1), None) for j in jobs]
            with patch.object(trainer, 'status'), patch.object(trainer, 'reserve'):
                trainer.evaluate(pool, audit=True)
            self.assertTrue(read_checkpoint(trainer.latest)['metadata']['pending'])
            self.assertTrue(trainer.pending)
            self.assertFalse(any(trainer.courses.levels.values()))

    def test_migrated_quota_ignores_old_steps(self):
        from .train_r5 import continuation_quota
        base = dict(zip(TASKS, [4407,4428,4431,4550,5616]))
        self.assertEqual(continuation_quota(base, base, 500, 20),
                         dict(walk=375, turn=250, arc=375, up=1000, down=500))
        self.assertEqual(continuation_quota(dict(base, down=6133), base, 500, 21)['down'], 483)

    def test_migration_full_state_resume_and_frozen_gates(self):
        from argparse import Namespace
        from . import train_r5 as tr
        from .r5_ppo import read_checkpoint
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root/'latest.pt'
            frozen = root/'check-000020'/'policy.pt'
            frozen.parent.mkdir()
            course = Courses()
            course.levels = {t: (0 if t == 'up' else 3) for t in TASKS}
            course.mastered = ['walk', 'turn', 'arc', 'down']
            course.steps = dict.fromkeys(TASKS, 4000)
            course.counts = dict.fromkeys(TASKS, 30)
            metadata = dict(updates=20, init='R5-B', contract=dict(seed=0),
                            courses=asdict(course), pending=False)
            agent = tr.PPO()
            sum(p.sum() for p in agent.params).backward()
            agent.optim.step()
            agent.save(source, metadata)
            agent.save(frozen, dict(metadata,pending=True))
            args = Namespace(out=root/'migration', init_r4=None, resume=None, seed=0,
                             eval_every=5, steps_per_task=500, disk_mb=16384, audit=False,
                             migrate_r5b=source, loss_mode='linear')
            args.out.mkdir()
            with self.assertRaisesRegex(ValueError, 'archived R5-B'):
                tr.Training(args).initialize()
            with patch.object(tr, 'B20_LATEST', tr.digest(source)), patch.object(
                    tr, 'B20_FROZEN', tr.digest(frozen)):
                a = tr.Training(args)
                a.initialize()
                x, y = map(read_checkpoint, (source, a.latest))
                for model in ('actor', 'critic'):
                    for name, value in x[model].items():
                        self.assertTrue(torch.equal(value,y[model][name]))
                self.assertTrue(torch.equal(x['rng'], y['rng']))
                for idx, params in x['optimizer']['state'].items():
                    for name,value in params.items():
                        self.assertTrue(torch.equal(value, y['optimizer']['state'][idx][name]))
                self.assertEqual(a.stage_steps(), dict.fromkeys(TASKS, 0))
                a.updates, a.pending = 25, True
                a.save()
                args.resume, args.migrate_r5b = a.latest, None
                args.out = root/'resume'
                args.out.mkdir()
                b = tr.Training(args)
                b.initialize()
                self.assertTrue(b.pending)
                self.assertEqual(asdict(a.courses), asdict(b.courses))
                self.assertEqual(a.origin, b.origin)
                self.assertEqual(a.courses.suite(), b.courses.suite())
                pool = Mock()
                pool.map.side_effect = lambda fn,jobs,**kw: [
                    (dict(task=j.task, options=j.options, passed=True, critical=False,
                          fallbacks=0, steps=1), None) for j in jobs]
                with patch.object(b, 'status'), patch.object(b, 'reserve'):
                    b.evaluate(pool)
                self.assertFalse(b.pending)
                self.assertNotEqual(asdict(a.courses), asdict(b.courses))
                self.assertTrue(all(j.loss_mode == 'linear' and j.seed is None
                                    for j in pool.map.call_args.args[1]))
                args.steps_per_task = 300
                with self.assertRaisesRegex(ValueError,'contract mismatch'):
                    tr.Training(args).initialize()
