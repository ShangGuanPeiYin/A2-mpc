"""Contract tests for the shared curriculum, without requiring local r4 artifacts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .eval_tuning import CASES, digest
from .tuning_reward import FIELDS

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, 'optional training dependency torch unavailable')
class SharedTrainingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def trainer(self, name, resume=None, shared=True):
        from .ppo import PPO
        from .train_tuning import Training

        out = self.root/name
        out.mkdir()
        args = SimpleNamespace(out=out, shared=shared, mode='full', seed=7,
                               stage_updates=100, eval_every=10, wall_seconds=100,
                               disk_mb=2048, max_steps=10000, resume=resume, updates=1)
        train = Training(args)
        train.ppo = PPO()
        train.scales = np.ones(len(FIELDS))
        return train

    def test_init_r4_and_restore_mid_block(self):
        old = self.trainer('r4', shared=False)
        old.stage, old.updates, old.episodes = 2, 40, 120
        old.stage1_warmstart_applied = True
        old.save()
        new = self.trainer('shared')
        new.args.init_r4 = old.checkpoint
        with self.assertRaisesRegex(ValueError, 'validated r4'):
            new.initialize_shared()
        with patch('a2_stairs.train_tuning.R4_SHA256', digest(old.checkpoint)):
            new.initialize_shared()
        self.assertEqual((new.updates, new.episodes, new.stage_updates), (40, 120, 0))
        self.assertTrue(new.stage1_warmstart_applied)
        torch.testing.assert_close(new.ppo.actor.state_dict(), old.ppo.actor.state_dict())
        torch.testing.assert_close(new.ppo.critic.state_dict(), old.ppo.critic.state_dict())
        for _ in range(4):
            new.curriculum.draw(new.rng)
        new.pending_eval = True
        new.previous_passes = {case: case == 'nominal' for case in CASES}
        new.save()
        restored = self.trainer('resumed', new.checkpoint)
        restored.restore()
        self.assertTrue(restored.pending_eval)
        self.assertEqual(restored.previous_passes, new.previous_passes)
        for _ in range(25):
            self.assertEqual(new.curriculum.draw(new.rng), restored.curriculum.draw(restored.rng))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.trainer('serial', new.checkpoint, shared=False).restore()

    def test_collect_keeps_full_episodes_and_minimum_steps(self):
        trainer = self.trainer('early')
        with patch.object(trainer, 'shared_batch', return_value=[(np.zeros(75),)]*4) as collect:
            episodes, size = trainer.collect()
        self.assertEqual(collect.call_count, 2)
        self.assertEqual((len(episodes), size), (8, 600))

    def test_jobs_share_version_and_use_independent_seeds(self):
        trainer = self.trainer('jobs')
        trainer.save()
        trainer.pool = Mock()
        trainer.pool.map.return_value = [({}, 1.)]*4
        with patch.object(trainer, 'consume'), patch.object(trainer, 'status'):
            trainer.shared_batch()
        jobs = trainer.pool.map.call_args.args[1]
        self.assertEqual(len({j.seed for j in jobs}), 4)
        self.assertEqual({j.sha256 for j in jobs}, {digest(trainer.checkpoint)})
        self.assertEqual({j.group for j in jobs}, {'combined', 'nominal', 'friction', 'perception'})
        self.assertEqual(jobs[0].argv[jobs[0].argv.index('--bias-step')+1], '9')

    def test_worker_forwards_argument_errors(self):
        from .shared_rollouts import Job, simulate_job
        model = self.root/'test.pt'
        model.touch()
        job = Job('test', 'nominal', self.root, 'full', model, digest(model))
        with patch('a2_stairs.shared_rollouts.load_policy'), \
                patch('a2_stairs.shared_rollouts.run_episode', side_effect=SystemExit(2)), \
                self.assertRaisesRegex(RuntimeError, 'exited with 2'):
            simulate_job(job)

    def test_frozen_suite_and_regression_tracking(self):
        from .ppo import read_checkpoint
        trainer = self.trainer('evaluate')
        trainer.previous_passes = {'mu0.35': True}
        trainer.pending_eval = True
        trainer.save()
        trainer.pool = Mock()

        def validate(fn, jobs):
            self.assertEqual([j.case for j in jobs], list(CASES))
            self.assertTrue(all(j.seed is None for j in jobs))
            for job in jobs:
                job.folder.mkdir()
                yield dict(runtime_error=False, policy_active=True,
                           policy_decisions=100, policy_pass=job.case != 'mu0.35'), 1.

        trainer.pool.map.side_effect = validate
        with patch('a2_stairs.train_tuning.preserve_event'), patch.object(trainer, 'status'):
            trainer.evaluate()
        event = json.loads((trainer.out/'events.jsonl').read_text())
        self.assertEqual(event['regressions'], ['mu0.35'])
        self.assertEqual(event['after']['perception'], 1)
        self.assertEqual(event['after']['friction'], 2)
        self.assertFalse(trainer.completed)
        self.assertEqual(trainer.steps, 1100)
        self.assertFalse((trainer.out/'check-000000/passed.pt').exists())
        meta = read_checkpoint(trainer.checkpoint)['metadata']
        self.assertFalse(meta['pending_eval'])
        self.assertEqual(meta['curriculum']['perception'], 1)
