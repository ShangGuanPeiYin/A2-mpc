"""Five independent locomotion curricula. Options describe the plant, never actor inputs."""
from dataclasses import dataclass, field
import math
import random

from .eval_tuning import CASES
from .flat import DIRECTIONS
from .tuning import TASKS

# One paired progression per route. Difficult probes remain in the final audit
# even when they do not control advancement.
UP = (('nominal',), ('mu0.55', 'height-0.01', 'height0.01'),
      ('mu0.45', 'map-0.02', 'map0.02'), ('combined',))
PROBES = ('mu0.35', 'height-0.02', 'height0.02')


def ascent(case):
    return dict(case=case, argv=CASES[case].copy())


def flat(task, directions, speed, rate, n, mu):
    return dict(directions=['turn'] if task == 'turn' else list(directions),
                speed=speed, half_steps=n, yaw_rate=rate, friction=mu)


def descent(level, seed, solid=False, mu=.6):
    return dict(steps=(3, 6, 10, 20)[level], rise=(.15, .18, .20, None)[level],
                seed=seed, solid=solid, gait='crawl', friction=mu)


def exam(task, level):
    """Frozen gates use no training RNG. At higher tiers retain a nominal anchor."""
    if task == 'up':
        return [ascent(c) for tier in UP[:level+1] for c in tier]
    if task == 'down':
        return [descent(level, 2026, solid) for solid in ([False, True] if level >= 2 else [False])]
    speed = (.15, .18, .20, .22)[level]
    if task == 'walk':
        directions = (('front','back'), DIRECTIONS[::2], DIRECTIONS, DIRECTIONS[::-1])[level]
        return [flat(task, directions, speed, 0., 4, .6)]
    rate = (.25, .35, .40, .45)[level]
    return [flat(task, [direction], speed, sign*rate, 8, .6)
            for sign, direction in ((1, 'front'), (-1, 'back' if level else 'front'))]


@dataclass
class Courses:
    levels: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    counts: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    steps: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    mastered: list = field(default_factory=list)

    def observe(self, results):
        if set(results) != set(TASKS) or not all(type(v) is bool for v in results.values()):
            raise ValueError('incomplete five-task evaluation')
        self.mastered = [t for t in TASKS if self.levels[t] == 3 and results[t]]
        for task, passed in results.items():
            self.levels[task] = min(3, max(0, self.levels[task] + (1 if passed else -1)))

    def draw(self, task, seed):
        # Independent episode streams, even if another task finishes early.
        i = self.counts[task]
        self.counts[task] += 1
        rng = random.Random(f'{seed}:{task}:{i}')
        level = self.levels[task]
        if i % 5 == 1:
            level = 0
        if task == 'up':
            if i % 20 == 0:
                # Early combination below the first perception gate.
                return dict(case='mixed', argv=['--plant-friction', '0.55', '--height-bias',
                            str(rng.choice([-.005, .005])), '--bias-step', '9', '--refine-height'])
            if i % 20 == 19:
                return ascent(PROBES[(i//20) % len(PROBES)])
            if level == 0:
                return ascent(('nominal', 'nominal', 'mu0.55', 'height-0.01', 'height0.01')[i % 5])
            return ascent(rng.choice(UP[level]))
        mu = .6 if i % 3 else (.55, .55, .5, .45)[level]
        if task == 'down':
            if level == 3 and i % 4 == 2:
                return dict(auto=True, steps=6, rise=None, seed=rng.randrange(2**31), friction=mu)
            return descent(level, rng.randrange(2**31), level >= 2 and bool(i % 2), mu)
        speed = rng.uniform(.1, (.15, .18, .20, .25)[level])
        rate = (1 if i % 2 else -1)*rng.uniform(.18, (.30, .35, .4, .5)[level])
        n = rng.randint(7, 11)
        if task == 'turn':
            return flat(task, [], speed, rate, n, mu)
        if task == 'walk':
            if level == 3:
                def segment():
                    angle = rng.uniform(-math.pi, math.pi)
                    return [[speed*math.cos(angle), speed*math.sin(angle), 0.]]*5
                return dict(commands=segment()+segment(), friction=mu)
            options = (DIRECTIONS[::4], DIRECTIONS[::2], DIRECTIONS)[level]
            return flat(task, [options[i % len(options)]], speed, 0., n, mu)
        if level == 3:
            return dict(commands=[[speed, 0., rate]]*6+[[speed, 0., -rate]]*6, friction=mu)
        return flat(task, [rng.choice((('front',), ('front', 'back'), DIRECTIONS)[level])],
                    speed, rate, n, mu)
