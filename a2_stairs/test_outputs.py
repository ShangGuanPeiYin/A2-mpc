"""Output allocation must not overwrite a previous run or an explicit resume."""
import contextlib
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
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (['--terrain', 'lidar'], ['--controller', 'v4'], ['--controller', 'v2']):
                with patch('sys.argv', ['run', '--policy', 'unused.pt', *options]), \
                        self.assertRaises(SystemExit) as err:
                    run.main()
                self.assertEqual(err.exception.code, 2)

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
