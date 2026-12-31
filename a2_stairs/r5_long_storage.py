"""Bound V4 long-run traces to the current run and the last full evaluation."""
import json
import os
import shutil

from .tuning import TASKS

MIB = 1024**2
MIN_FREE = 20 * 1024 * MIB
RAW_ARRAYS = ('motion.npz', 'tuning.npz', 'lidar_scans.npz', 'loads.npz')


def _bytes(root, sealed=None):
    """Completed, compacted checks are immutable. Only scan active outputs."""
    total = 0
    with os.scandir(root) as entries:
        for entry in entries:
            if sealed and entry.name in sealed:
                total += sealed[entry.name]
            elif entry.is_dir(follow_symlinks=False):
                total += _bytes(entry.path)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
    return total


def _compact(folder):
    """Only discard large simulator arrays inside cases in this check's report."""
    report = folder/'validation.json'
    if folder.is_symlink() or report.is_symlink() or not report.is_file():
        return
    for i, row in enumerate(json.loads(report.read_text())['cases']):
        task = row['task']
        if task not in TASKS or row.get('policy_deadline_exceeded'):
            continue
        case = folder/f'{i:02d}-{task}'
        if case.is_symlink() or not case.is_dir():
            continue
        for name in RAW_ARRAYS:
            path = case/name
            if not path.is_symlink() and path.is_file():
                path.unlink()


class Storage:
    """One instance per new training directory. Never discover old runs to prune."""

    def __init__(self, out):
        self.out = out
        self.previous = None
        self.sealed = {}

    def _check_root(self):
        if self.out.is_symlink() or any(p.is_symlink() for p in self.out.parents):
            raise ValueError('symlink in training output path')

    def reserve(self, n, disk_mb):
        from .train_tuning import StopBudget
        self._check_root()
        free = shutil.disk_usage(self.out).free - MIN_FREE
        remaining = disk_mb*MIB - _bytes(self.out, self.sealed)
        if min(free, remaining) < n*80*MIB:
            raise StopBudget('disk_mb')

    def keep_failure(self, job_out, task):
        """Retain one full failed rollout per task. All metrics remain in episodes.jsonl."""
        self._check_root()
        base = self.out/'failures'
        if (task not in TASKS or job_out.parent != self.out or job_out.is_symlink()
                or base.is_symlink()):
            raise ValueError('invalid failed rollout path')
        dest = base/task
        if dest.is_symlink() or dest.exists():
            return
        dest.mkdir(parents=True)
        for path in job_out.iterdir():
            if not path.is_symlink() and path.is_file():
                shutil.copyfile(path, dest/path.name)

    def after_evaluation(self, update):
        """Rotate the previous gate only after a new gate has been written in full."""
        self._check_root()
        current = self.out/f'check-{update:06d}'
        report = current/'validation.json'
        if current.is_symlink() or report.is_symlink() or not report.is_file():
            raise ValueError('missing completed evaluation')
        old = self.previous
        if old and old != current and not old.is_symlink():
            _compact(old)
            _compact(old/'confirmation')
            self.sealed[old.name] = _bytes(old)
        self.previous = current
