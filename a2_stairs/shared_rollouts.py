"""CPU workers sample a single immutable PPO checkpoint per batch."""
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .eval_tuning import digest, run_episode
from .ppo import HYPER, load_policy


@dataclass(frozen=True)
class Job:
    source: str
    case: str
    folder: Path
    mode: str
    checkpoint: Path
    sha256: str
    group: str = 'validation'
    argv: tuple = ()
    seed: int | None = None


def simulate_job(job):
    torch.set_num_threads(1)
    start = time.monotonic()
    if digest(job.checkpoint) != job.sha256:
        raise RuntimeError('rollout checkpoint mismatch')
    actor = load_policy(job.checkpoint)
    if job.seed is not None:
        torch.manual_seed(job.seed)
        std = torch.tensor(HYPER['std'])

        def policy(obs):
            return torch.distributions.Normal(torch.from_numpy(actor(obs)), std).sample().numpy()
    else:
        policy = actor
    try:
        row = run_episode(policy, job.source, job.mode, job.case, job.folder,
                          scenario=job.argv if job.seed is not None else None)
    except SystemExit as exc:
        # Pool only sends Exception subclasses back to the trainer.
        raise RuntimeError(f'{job.source}: simulation exited with {exc.code}') from exc
    return row, time.monotonic()-start
