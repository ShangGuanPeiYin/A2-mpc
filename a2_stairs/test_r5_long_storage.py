"""Retention and disk limits for V4 long runs, without running the simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .r5_long_storage import MIB, MIN_FREE, RAW_ARRAYS, Storage, _bytes


def gate(folder):
    case = folder/'00-up'
    case.mkdir(parents=True)
    (folder/'validation.json').write_text(json.dumps({'cases': [{'task': 'up'}]}))
    for name in (*RAW_ARRAYS, 'steps.csv', 'replay.npz', 'reward.npz', 'episode.json'):
        (case/name).write_text('sim')
    return case


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/'train'
        self.out.mkdir()
        self.storage = Storage(self.out)

    def test_rotate_only_completed_checks_in_this_run(self):
        prior = gate(self.out/'check-000045')
        old = self.out/'check-000050'
        main = gate(old)
        confirmation = gate(old/'confirmation')
        audit = gate(old/'audit')
        unrelated = old/'99-up'
        unrelated.mkdir()
        (unrelated/'motion.npz').touch()
        (old/'policy.pt').touch()
        self.storage.after_evaluation(50)
        with self.assertRaises(ValueError):
            self.storage.after_evaluation(55)
        self.assertTrue((main/'motion.npz').exists())
        current = gate(self.out/'check-000055')
        self.storage.after_evaluation(55)
        for folder in (main, confirmation):
            for name in RAW_ARRAYS:
                self.assertFalse((folder/name).exists())
            for name in ('steps.csv', 'replay.npz', 'reward.npz', 'episode.json'):
                self.assertTrue((folder/name).exists())
        for folder in (prior, current, audit, unrelated):
            self.assertTrue((folder/'motion.npz').exists())
        self.assertTrue((old/'policy.pt').exists())
        self.assertEqual(_bytes(self.out), _bytes(self.out, self.storage.sealed))
        self.assertEqual(self.storage.sealed, {old.name: _bytes(old)})

    def test_symlinks_do_not_lead_into_another_run(self):
        external = gate(self.out.parent/'history')
        old = self.out/'check-000050'
        main = gate(old)
        (old/'confirmation').symlink_to(external.parent)
        (main/'motion.npz').unlink()
        (main/'motion.npz').symlink_to(external/'motion.npz')
        (old/'01-up').symlink_to(external)
        (old/'validation.json').write_text(json.dumps({'cases': [{'task': 'up'}]*2}))
        self.storage.after_evaluation(50)
        gate(self.out/'check-000055')
        self.storage.after_evaluation(55)
        self.assertTrue((main/'motion.npz').is_symlink())
        for name in RAW_ARRAYS:
            self.assertTrue((external/name).is_file())
        (self.out/'failures').symlink_to(external)
        with self.assertRaises(ValueError):
            self.storage.keep_failure(self.out/'up-000001', 'up')
        self.assertFalse((external/'up').exists())

    def test_failure_samples_are_bounded_per_task(self):
        for task in ('down', 'up'):
            for i in (1, 2):
                job = self.out/f'{task}-00000{i}-retry1'
                job.mkdir()
                (job/'episode.json').write_text(str(i))
                self.storage.keep_failure(job, task)
            self.assertEqual((self.out/'failures'/task/'episode.json').read_text(), '1')
        self.assertEqual(len(list((self.out/'failures').iterdir())), 2)

    def test_reserve_enforces_both_limits_and_counts_retired_gates(self):
        try:
            from .train_tuning import StopBudget
        except ModuleNotFoundError:
            self.skipTest('optional torch unavailable')
        gate(self.out/'check-000050')
        self.storage.after_evaluation(50)
        gate(self.out/'check-000055')
        self.storage.after_evaluation(55)
        with patch('shutil.disk_usage') as usage:
            usage.return_value.free = MIN_FREE + 80*MIB
            self.storage.reserve(1, 81)
            with self.assertRaises(StopBudget):
                self.storage.reserve(1, 80)
            usage.return_value.free -= 1
            with self.assertRaises(StopBudget):
                self.storage.reserve(1, 1024)
