"""Episode scheduling for a single policy under coupled terrain uncertainties."""
from dataclasses import asdict, dataclass, field

from .eval_tuning import CASES


FRICTION = [['mu0.55'], ['mu0.45'], ['mu0.35']]
PERCEPTION = [['height-0.01', 'height0.01'], ['height-0.02', 'height0.02'],
              ['map-0.02', 'map0.02']]
GROUPS = ['nominal', 'friction', 'perception', 'combined']
QUOTAS = [[4, 8, 7, 1], [4, 6, 6, 4], [3, 4, 4, 9], [2, 3, 3, 12]]
SCHEDULE = dict(version=2, groups=GROUPS, episodes_per_block=QUOTAS,
                friction=FRICTION, perception=PERCEPTION, replay_probability=.25,
                height_cap_m=[.005, .01, .02, .02], introductory_mu=.575)


def next_level(route, level, passes):
    """Only retain a contiguous prefix, and test at most one new level."""
    limit = min(len(route), level + int(passes['nominal']))
    for index in range(limit):
        if not all(passes[case] for case in route[index]):
            return index
    return limit


def sampling_block(phase, first, rng):
    """Deal quotas across four-episode batches without rounding small shares away."""
    quota = QUOTAS[phase]
    opening = []
    if first:
        opening = GROUPS[:3]
        rng.shuffle(opening)
        opening.insert(0, 'combined')
        quota = [n-1 for n in quota]
    cards = [g for g, n in zip(GROUPS, quota) for _ in range(n)]
    count = len(cards) // 4
    batches = [cards[i::count] for i in range(count)]
    rng.shuffle(batches)
    for batch in batches:
        rng.shuffle(batch)
        opening.extend(batch)
    return opening[::-1]  # consumed with pop()


def route_case(route, level, rng, paired=None):
    target = min(level, len(route)-1)
    if target and rng.random() < SCHEDULE['replay_probability']:
        target = rng.randrange(target)
    # Keep the same RNG consumption even when the second sign is predetermined.
    choices = route[target]
    case = rng.choice(choices)
    if paired is not None:
        if paired[target] is None:
            paired[target] = choices[1 - choices.index(case)]
        else:
            case, paired[target] = paired[target], None
    return case


@dataclass
class Curriculum:
    """Levels count mastered tiers. Start from the r4 check-40 validation."""
    friction: int = 2
    perception: int = 0
    nominal: bool = True
    completed: bool = False
    first: bool = True
    pending: list = field(default_factory=list)
    paired: list = field(default_factory=lambda: [None] * len(PERCEPTION))

    def __post_init__(self):
        for level in (self.friction, self.perception):
            if type(level) is not int or not 0 <= level <= 3:
                raise ValueError('invalid curriculum level')
        if any(type(flag) is not bool for flag in (self.nominal, self.completed, self.first)):
            raise ValueError('invalid curriculum flag')
        if (not isinstance(self.pending, list) or any(g not in GROUPS for g in self.pending)
                or any(self.pending.count(g) > n for g, n in zip(GROUPS, QUOTAS[self.phase]))
                or (self.first and self.pending)):
            raise ValueError('invalid curriculum sampling block')

        if (not isinstance(self.paired, list) or len(self.paired) != len(PERCEPTION)
                or any(x is not None and x not in tier for x, tier in zip(self.paired, PERCEPTION))):
            raise ValueError('invalid pending perception sign')

    def to_dict(self):
        return asdict(self)

    @property
    def phase(self):
        total = self.friction + self.perception if self.nominal else 0
        return sum(total >= threshold for threshold in (3, 5, 6))

    def observe(self, passes):
        if passes.keys() != CASES.keys() or any(type(x) is not bool for x in passes.values()):
            raise ValueError('expected boolean results for all 11 frozen cases')
        previous = self.phase
        self.friction = next_level(FRICTION, self.friction, passes)
        self.perception = next_level(PERCEPTION, self.perception, passes)
        self.nominal = passes['nominal']
        self.completed = all(passes.values())
        if self.phase != previous:
            self.pending.clear()

    def _combined(self, rng):
        # Before either first gate, use a smaller perturbation than its test case.
        mu = (float(CASES[rng.choice(FRICTION[:self.friction])[0]][1])
              if self.friction else SCHEDULE['introductory_mu'])
        cap = SCHEDULE['height_cap_m'][self.perception]
        height = rng.choice([-1, 1]) * round(rng.uniform(.005, cap), 5)
        args = ['--plant-friction', str(mu), '--height-bias', str(height),
                '--bias-step', '9', '--refine-height']
        if self.perception == len(PERCEPTION):
            # argparse treats negative exponents such as -9e-05 as options.
            args += ['--map-dx', f'{rng.uniform(-.02, .02):.5f}',
                     '--yaw-deg', f'{rng.uniform(-5., 5.):.3f}']
        return 'combined', 'randomized', args

    def draw(self, rng):
        if self.completed:
            raise ValueError('curriculum already complete')
        if not self.pending:
            self.pending = sampling_block(self.phase, self.first, rng)
            self.first = False
        group = self.pending.pop()
        if group == 'combined':
            return self._combined(rng)
        if group == 'friction':
            case = route_case(FRICTION, self.friction, rng)
        elif group == 'perception':
            case = route_case(PERCEPTION, self.perception, rng, self.paired)
        else:
            case = 'nominal'
        return group, case, CASES[case].copy()
