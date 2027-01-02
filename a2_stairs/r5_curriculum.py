"""Independent R5-B skill and disturbance gates, separate from the legacy audit.

The V3 path perturbs the scene map. V4 perturbs only LiDAR estimates.
Descent randomises physical stairs. The mu=.35 and 2 cm height probes stay in the audit.
"""
from dataclasses import dataclass, field
import math
import random

from .r5_acceptance import CONTINUOUS_LIMIT, LOSS_FRACTION, LOSS_LIMIT
from .r5_tasks import TASKS, DIRECTIONS, descent, exam, flat

STAIRS = (3, 6, 10, 20)
FRICTION = (.60, .55, .45, .40)
HEIGHT = (0., .005, .010, .015)
MAP = (0., .010, .020, .030)
# Indices into FRICTION, HEIGHT, MAP. C0 is always sampled, even at startup.
COMBINED = ((1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 3, 2))
UP_AXES = ('friction', 'height', 'map', 'combined')
UP_WEIGHTS = {'skill': 20, 'friction': 25, 'height': 18, 'map': 17, 'combined': 20}
FLAT_WEIGHTS = {'skill': 60, 'friction': 40}


def course_result(row):
    """Derive a curriculum-only decision. Never alter the scored rollout or audit."""
    critical = row.get('critical', False) or row['fallbacks'] > 0
    result = dict(course_passed=row['passed'] and not critical,
                  course_critical=critical, quality_flags=[])
    if row['task'] != 'up' or row['options'].get('controller') != 'v4':
        return result
    record = row.get('assessment') or {}
    failures = set(record.get('failures', ()))
    quality = failures & {'continuous_loss', 'min_loaded_edge_m'}
    if not quality or failures != quality:
        return result
    # An edge *measurement* is required: the strict gate also reports a
    # missing edge value with the same failure code. A point on or outside
    # the tread is not a small positive clearance.
    edge = record.get('min_loaded_edge_m')
    total = record.get('unplanned_loss_s')
    longest = record.get('longest_loss_s')
    fraction = record.get('loss_fraction')
    valid = (row.get('success') is True and not row['fallbacks']
             and record.get('completed') is True and record.get('contact_critical') is False
             and record.get('policy_active') is True and record.get('policy_disabled') is False
             and record.get('runtime_error') is False
             and record.get('under_two_s') == record.get('multi_loss_s') == 0
             and all(type(x) in (float, int) and math.isfinite(x)
                     for x in (edge, total, longest, fraction))
             and edge > 0 and 0 <= longest <= total <= LOSS_LIMIT
             and 0 <= fraction <= LOSS_FRACTION
             and ('continuous_loss' in quality) == (longest > CONTINUOUS_LIMIT)
             and row.get('critical') == ('min_loaded_edge_m' in quality)
             and set(record.get('strict_failures', ())) <= {'unplanned_loss_s', 'min_loaded_edge_m'})
    return dict(course_passed=valid, course_critical=not valid,
                quality_flags=sorted(quality) if valid else [])


def _initial():
    return {**{task+':friction': 1 for task in TASKS},
            'up:height': 1, 'up:map': 1, 'up:combined': 0}


def _up(axis, level, yaw, sign, map_sign):
    """Disturbance probes always use the full flight, independent of skill changes."""
    f, h, x = dict(skill=(0, 0, 0), friction=(level, 0, 0),
                   height=(0, level, 0), map=(0, 0, level),
                   combined=COMBINED[level])[axis]
    args = []
    if axis == 'skill' and level < 3:
        args += ['--steps', str(STAIRS[level])]
    if f:
        args += ['--plant-friction', str(FRICTION[f])]
    if h:
        args += ['--height-bias', str(sign*HEIGHT[h]), '--bias-step', '9', '--refine-height']
    if x:
        args += ['--map-dx', str(map_sign*MAP[x])]
    if yaw:
        args += ['--yaw-deg', str(yaw)]
    return dict(case=axis if args else 'nominal', argv=args)


def _non_up(task, level, mu, i, rng=None):
    """Vary real commands, not labels. For L3 descent the seed generates 20 heights."""
    if task == 'down':
        seed = 4000+i if rng is None else rng.randrange(2**31)
        if rng and level == 3 and rng.random() < .20:
            return dict(auto=True, steps=6, rise=None, seed=seed, friction=mu)
        opts = descent(level, seed, level >= 2 and bool(i % 2), mu)
        if level < 3:
            opts['rise'] -= .001*i
        return opts

    fraction = rng.uniform(.65, 1.) if rng else 1.-.02*i
    speed = (.15, .18, .20, .22)[level]*fraction
    rate = (-1 if i%2 else 1)*(.25, .35, .40, .45)[level]*fraction
    if task == 'turn':
        return flat(task, [], speed, rate, 8, mu)
    if level == 3:
        if task == 'arc':
            return dict(commands=[[speed, 0., rate]]*6+[[speed, 0., -rate]]*6, friction=mu)
        angle = rng.uniform(-math.pi, math.pi) if rng else math.pi*i/5
        vx, vy = speed*math.cos(angle), speed*math.sin(angle)
        return dict(commands=[[vx, vy, 0.]]*5+[[-vy, vx, 0.]]*5, friction=mu)
    names = DIRECTIONS[::(4, 2, 1)[level]] if task == 'walk' else (
        ('front',), ('front', 'back'), DIRECTIONS)[level]
    return flat(task, [names[i % len(names)]], speed, rate if task == 'arc' else 0., 8, mu)


@dataclass
class Curriculum:
    levels: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    counts: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    steps: dict = field(default_factory=lambda: dict.fromkeys(TASKS, 0))
    mastered: list = field(default_factory=list)
    perturbations: dict = field(default_factory=_initial)
    streak: dict = field(default_factory=dict)
    weak: list = field(default_factory=list)
    rounds: int = 0
    credits: dict = field(default_factory=dict)

    def ascent_options(self, options):
        return options

    @classmethod
    def from_legacy(cls, courses):
        # The validated B20 checkpoint climbed 20 stairs at nominal. Its old
        # 'up' level encoded perturbations, not flight length. Re-test L3.
        levels = dict(courses['levels'], up=3)
        return cls(levels, courses['counts'].copy(), courses['steps'].copy(),
                   [t for t in courses['mastered'] if t != 'up'])

    def draw(self, task, seed):
        i = self.counts[task]
        self.counts[task] += 1
        rng = random.Random(f'r5:{seed}:{task}:{i}')
        weights = UP_WEIGHTS if task == 'up' else FLAT_WEIGHTS
        # Weighted round-robin within this task. Keep fractional credits across
        # updates and weakness changes, while scenario parameters stay random.
        shares = {a: w*(2 if task+':'+a in self.weak else 1) for a,w in weights.items()}
        credit = self.credits.setdefault(task, dict.fromkeys(weights, 0.))
        total = sum(shares.values())
        for axis, w in shares.items():
            credit[axis] += w/total
        axis = max(weights, key=credit.get)
        credit[axis] -= 1.
        level = self._level(task, axis)
        if task == 'up':
            yaw = 0. if rng.random() < .5 else round(rng.uniform(-1., 1.), 4)
            return self.ascent_options(_up(axis, level, yaw, rng.choice([-1, 1]), rng.choice([-1, 1])))
        return _non_up(task, level if axis == 'skill' else 3,
                       FRICTION[level] if axis == 'friction' else .6, rng.randrange(10), rng)

    def _level(self, task, axis):
        return self.levels[task] if axis == 'skill' else self.perturbations[task+':'+axis]

    def _routes(self):
        for axis in UP_AXES:
            yield 'up', axis
        if self.rounds % 2:
            yield 'up', 'skill'
        for task in ('walk', 'turn', 'arc', 'down'):
            skill = (task in ('walk', 'turn')) == (self.rounds % 2 == 0)
            yield task, 'skill' if skill else 'friction'

    def _cases(self, task, axis):
        level = self._level(task, axis)
        for i in range(10):
            if task == 'up':
                # Same yaw grid for each sign, covering the zero-yaw reference.
                signed = axis in ('height', 'map', 'combined')
                yaw = (i//2-2)*.5 if signed else (i-5)*.2
                sign = -1 if i % 2 else 1
                map_sign = -sign if axis == 'combined' and (i//2)%2 else sign
                yield _up(axis, level, round(yaw, 2), sign, map_sign)
            else:
                yield _non_up(task, level if axis == 'skill' else 3,
                              FRICTION[level] if axis == 'friction' else .6, i)

    def _plan(self):
        # One physical simulation per distinct case, including common anchors.
        jobs = []
        def add(task, opts):
            if task == 'up':
                opts = self.ascent_options(opts)
            if (task, opts) not in jobs:
                jobs.append((task, opts))
            return jobs.index((task, opts))

        anchors = {t: [add(t, opt) for opt in exam(t, 0)] for t in TASKS}
        groups = {(task, axis): [add(task, o) for o in self._cases(task, axis)]
                  for task, axis in self._routes()}
        return jobs, anchors, groups

    def suite(self):
        return self._plan()[0]

    def observe(self, rows):
        """Apply a single complete frozen evaluation atomically; audits never call this."""
        jobs, anchors, groups = self._plan()
        if len(rows) != len(jobs) or any(
                (r['task'], r['options']) != job or type(r['passed']) is not bool
                or type(r['critical']) is not bool or type(r['fallbacks']) is not int
                or r['fallbacks'] < 0 for r, job in zip(rows, jobs)):
            raise ValueError('incomplete or mismatched frozen evaluation')
        decisions = [course_result(row) for row in rows]
        severe = [r['course_critical'] for r in decisions]
        passed = [r['course_passed'] for r in decisions]
        report = {}
        for task, slots in anchors.items():
            if all(passed[i] for i in slots):
                continue
            # A failed anchor invalidates stale mastery even on off-rotation gates.
            self.mastered = [tag for tag in self.mastered if tag.split(':')[0] != task]
            for key in list(self.streak):
                if key.startswith(task+':') and self.streak[key] > 0:
                    self.streak[key] = 0
        for (task, axis), indices in groups.items():
            key = task+':'+axis
            level = self._level(task, axis)
            nominal = all(passed[i] for i in anchors[task])
            critical = any(severe[i] for i in indices+anchors[task])
            hits = sum(passed[i] for i in indices)
            if len(set(indices)) != 10:
                raise ValueError('duplicate gate case')
            direction = 1 if hits >= 9 and nominal and not critical else -1 if hits < 5 else 0
            last = self.streak.get(key, 0)
            streak = last+direction if last*direction > 0 else direction
            target = level
            if streak >= 2:
                target = min(3, level+1)
            elif streak <= -2:
                target = max(0 if axis in ('skill', 'combined') else 1, level-1)
            if axis == 'combined':
                # Advance only as far as the independently cleared components.
                reached = [self.perturbations['up:'+a] - int('up:'+a not in self.mastered)
                           for a in UP_AXES[:3]]
                while target and any(a > b for a,b in zip(COMBINED[target], reached)):
                    target -= 1
            self.streak[key] = streak if level == target and abs(streak) < 2 else 0
            if axis == 'skill':
                self.levels[task] = target
            else:
                self.perturbations[key] = target
            tag = task if axis == 'skill' else key
            if tag in self.mastered and (direction != 1 or target < 3):
                self.mastered.remove(tag)
            if level == target == 3 and streak >= 2 and tag not in self.mastered:
                self.mastered.append(tag)
            if key in self.weak:
                self.weak.remove(key)
            if hits < 7 or not nominal or critical:
                self.weak.append(key)
            signs = {}
            if axis in ('height', 'map', 'combined'):
                for flag in ('--height-bias', '--map-dx', '--lidar-height-bias', '--lidar-map-dx'):
                    argv = [rows[i]['options']['argv'] for i in indices]
                    if flag in argv[0]:
                        positive = [float(a[a.index(flag)+1]) > 0 for a in argv]
                        signs[flag] = {'positive': sum(passed[i] for i,pos in zip(indices, positive) if pos),
                                       'negative': sum(passed[i] for i,pos in zip(indices, positive) if not pos)}
            report[key] = dict(before=level, after=target, hits=hits, total=len(indices),
                               nominal=nominal, critical=critical, streak=self.streak[key],
                               indices=indices, hits_per_sign_out_of_five=signs)
        self.rounds += 1
        return report


@dataclass
class LidarCurriculum(Curriculum):
    """LiDAR ascent keeps separate quality and promotion decisions."""
    contact_height_align: bool = False

    @classmethod
    def transfer(cls, courses, *, contact_height_align=False):
        from copy import deepcopy
        state = cls(**deepcopy(courses), contact_height_align=contact_height_align)
        state.levels['up'] = 3
        state.perturbations.update({k: v for k, v in _initial().items() if k.startswith('up:')})
        state.credits.pop('up', None)
        state.streak = {k: v for k, v in state.streak.items() if not k.startswith('up:')}
        state.mastered = [k for k in state.mastered if k.split(':')[0] != 'up']
        state.weak = [k for k in state.weak if not k.startswith('up:')]
        return state

    def ascent_options(self, options):
        args = options['argv'].copy()
        steps = 20
        if '--steps' in args:
            index = args.index('--steps')
            steps = int(args[index+1])
            del args[index:index+2]
        # Keep signs, seed-independent yaw grid, flight length and physical friction.
        # The V3 touchdown filter uses scene feedback and is deliberately excluded.
        names = {'--height-bias': '--lidar-height-bias', '--map-dx': '--lidar-map-dx'}
        argv = [names.get(s, s) for s in args if s != '--refine-height']
        argv.extend(['--control-mu', '.25', '--control-guard', '--sparse-cost'])
        if self.contact_height_align:
            argv.append('--contact-height-align')
        return dict(options, argv=argv, steps=steps, controller='v4')
