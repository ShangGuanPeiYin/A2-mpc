"""Worktree-local directories for independent A2 experiments."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

LOGS = Path(__file__).resolve().parents[1] / 'logs'


def new_run(experiment):
    """Reserve a unique output directory, even for simultaneous launches."""
    parent = LOGS / experiment
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path(mkdtemp(prefix=stamp + '_', dir=parent))
    print(f'Output: {out}', flush=True)
    return out


def simulation_files(out):
    """Only files produced by the standalone simulator, excluding a caller's run.log."""
    names = ('settings.json', 'summary.json', 'steps.csv', 'contacts.csv', 'replay.npz',
             'motion.npz', 'tuning.npz', 'corrections.json', 'lidar_maps.json', 'lidar_scans.npz')
    return [out / name for name in names if (out / name).exists() or (out / name).is_symlink()]
