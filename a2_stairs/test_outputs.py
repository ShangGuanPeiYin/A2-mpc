"""Output allocation must not overwrite a previous run or an explicit resume."""
import contextlib
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import batch, outputs, run


class OutputTests(unittest.TestCase):
    def test_worktree_root(self):
        self.assertEqual(outputs.LOGS, Path(__file__).resolve().parents[1] / 'logs')

    def test_single_launch(self):
        with TemporaryDirectory() as root, patch.object(outputs, 'LOGS', Path(root)), \
                patch.object(run, 'simulate', return_value=True) as simulate, \
                contextlib.redirect_stdout(io.StringIO()):
            with patch('sys.argv', ['run', '--controller', 'v3']):
                self.assertEqual(run.main(), 0)
                self.assertEqual(run.main(), 0)
            first, second = (call.args[0].out for call in simulate.call_args_list)
            self.assertNotEqual(first, second)
            for path in (first, second):
                self.assertTrue(path.is_dir())
                self.assertEqual(path.parent, Path(root) / 'v3_run')
                self.assertRegex(path.name, r'^\d{8}T\d{6}Z_')
            (first / 'run.log').touch()  # Created by batch and validation launchers.
            with patch('sys.argv', ['run', '--out', str(first)]):
                run.main()
                self.assertEqual(simulate.call_args.args[0].out, first)
                (first / 'settings.json').write_text('{}')
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    run.main()
                self.assertEqual(simulate.call_count, 3)

    def test_lidar_outputs_are_not_overwritten(self):
        with TemporaryDirectory() as root, patch.object(run, 'simulate') as simulate, \
                contextlib.redirect_stderr(io.StringIO()):
            for name in ('lidar_maps.json', 'lidar_scans.npz'):
                path = Path(root)/name
                path.touch()
                with patch('sys.argv', ['run', '--out', root]), self.assertRaises(SystemExit):
                    run.main()
                self.assertTrue(path.exists())
                path.unlink()
            simulate.assert_not_called()

    def test_policy_rejects_other_observation_sources(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'policy.pt'
            path.touch()
            for options, reason in ((['--controller', 'v3', '--terrain', 'lidar'], 'V3 with scene'),
                                    (['--controller', 'v4', '--terrain', 'scene'], 'V4 requires LiDAR'),
                                    (['--controller', 'v2'], 'V3 with scene')):
                with patch('sys.argv', ['run', '--policy', str(path), *options]), \
                        contextlib.redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as err:
                    run.main()
                self.assertEqual(err.exception.code, 2)
                self.assertIn(reason, log.getvalue())

    def test_v4_lidar_routes_shared_policy(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'policy.pt'
            argv = ['run', '--controller', 'v4', '--terrain', 'lidar',
                    '--policy', str(path), '--out', str(Path(root)/'episode')]
            with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()) as log, \
                    self.assertRaises(SystemExit) as err:
                run.main()
            self.assertEqual(err.exception.code, 2)
            self.assertIn('--policy file not found', log.getvalue())
            path.write_bytes(b'frozen')
            with patch('sys.argv', argv), patch('a2_stairs.r5_ppo.load_policy') as load, \
                    patch.object(run, 'simulate', return_value=True) as simulate:
                self.assertEqual(run.main(), 0)
            load.assert_called_once_with(path)
            args, tuner = simulate.call_args.args
            self.assertEqual((args.controller, args.terrain, tuner.task), ('v4', 'lidar', 'up'))
            self.assertIs(tuner.policy, load.return_value)
            self.assertEqual(tuner.source, hashlib.sha256(b'frozen').hexdigest())

    def test_batch_resume(self):
        with TemporaryDirectory() as root, patch.object(outputs, 'LOGS', Path(root)), \
                patch.object(batch, 'evaluate') as evaluate, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with patch('sys.argv', ['batch']):
                batch.main()
            original = evaluate.call_args.args[0].out
            self.assertEqual(original.parent, Path(root) / 'v2_batch')
            with patch('sys.argv', ['batch', '--resume']), self.assertRaises(SystemExit):
                batch.main()
            with patch('sys.argv', ['batch', '--resume', '--out', str(original)]):
                batch.main()
                self.assertEqual(evaluate.call_args.args[0].out, original)

    def test_interrupted_case_keeps_evidence(self):
        with TemporaryDirectory() as root, patch.object(batch.subprocess, 'run'):
            folder = Path(root) / 'x+0.00_y+0.00_yaw+0'
            folder.mkdir()
            (folder / 'steps.csv').write_text('partial')
            (folder / 'notes').write_text('user')
            batch.run_case((Path(root), 20, True, [], 0, 0, 0))
            self.assertEqual(next(folder.glob('interrupted_*/steps.csv')).read_text(), 'partial')
            self.assertEqual((folder / 'notes').read_text(), 'user')
            self.assertFalse((folder / 'steps.csv').exists())
