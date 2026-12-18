"""Continuous stair references with optional online extension from sensed surfaces."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial.transform import Rotation

from .planner import Planner, Reference, RADIUS, LEFT, FRONT, blend


@dataclass
class DynamicReference(Reference):
    scheduled_loading: np.ndarray
    preview_pose: np.ndarray
    preview_rot: np.ndarray
    preview_vel: np.ndarray

# Clamped quintics with stationary endpoints. Lift before advancing on a riser.
_KNOTS = [0.]*6 + [.32, .55, .75] + [1.]*6
_RISE = BSpline(_KNOTS, [[0, 0]]*3 + [[0, 1], [.02, 1.35], [1, 1.31]] + [[1, 1]]*3, 5)
_FLAT = BSpline(_KNOTS, [[0, 0]]*3 + [[.23, .046], [.5, .069], [.86, .046]] + [[1, 0]]*3, 5)


def swing(a, b, u, duration):
    rising = b[2]-a[2] > .05
    arc = _RISE if rising else _FLAT
    scale = b-a
    if not rising:
        scale[2] = 1.
    xyz = [arc(u, nu=j)[..., [0, 0, 1]] * scale / duration**j for j in range(3)]
    xyz[0] += a
    return xyz


@dataclass
class Transfer:
    start: int
    end: int
    legs: tuple
    ids: np.ndarray
    goal: np.ndarray


class DynamicPlanner(Planner):
    """Use a shared sample clock for the body, independent foot arcs and MPC."""

    dt = .002
    preview_dt = .06
    release_force = 6.

    def __init__(self, stair_model, initial_feet, initial_base_pos, *, model, speed,
                 gait, prior, horizon):
        super().__init__(stair_model, initial_feet, initial_base_pos, model=model)
        self.horizon = horizon
        self.nodes = np.arange(horizon+1)*round(self.preview_dt/self.dt)
        self.index = 0
        self.active = {}
        self.delayed_ticks = 0
        self.recoveries = 0
        self.missing = np.zeros(4, int)
        self.recovery_ticks = 0
        self.fallback_pending = False
        self.fallback_used = False
        self.early = np.zeros(4, bool)
        self.transfers = []
        self.pending = 0
        self.wait = 0
        self.confirm = np.zeros(4, int)
        self.gait = gait
        self.crawl = gait == 'continuous-crawl' or (gait == 'auto' and speed < .19)
        self.speed = speed
        self.prior = prior
        self._plan()
        self.replans = 0
        if self.check_model is not None:
            self._validate_path()

    def _stations(self):
        stairs = self.stairs
        origin = stairs.surfaces[1].xmin
        top = stairs.steps+1
        width = np.clip(self.prior["half_width_m"]+.02, .18, .205)
        y = np.where(LEFT, width, -width)
        approach = np.array([-.1, -.1, -.54, -.54]) + origin
        count = max(2, round((origin-.32-self.base[0])/.2))
        yield self.feet.copy(), np.zeros(4, int)
        for i in range(1, count+1):
            target = np.column_stack((approach, y, np.full(4, stairs.surfaces[0].z+RADIUS)))
            ft = self.feet + (target-self.feet)*(i/count)
            ft[[0, 3], 0] -= .05
            ft[[1, 2], 0] += .05
            if i == count:
                ft[1, 0] -= .065
            yield ft, np.zeros(4, int)
        # A partial flight ends at its last observed tread. There is no
        # provisional platform or executable landing on an extrapolated riser.
        for i in range(1, stairs.steps + (4 if stairs.landing_seen else 1)):
            level = np.where(FRONT, i, i-2)
            ids = np.clip(level, 0, top)
            if stairs.run_m is None:
                x = origin + .2*level - .1
            else:
                x = np.empty(4)
                for leg, n in enumerate(level):
                    if n <= 0:
                        x[leg] = origin + (n-.5)*stairs.run_m
                    elif n <= stairs.steps:
                        surface = stairs.surfaces[n]
                        x[leg] = .5*(surface.xmin+surface.xmax)
                    else:
                        x[leg] = stairs.surfaces[top].xmin+(n-top+.5)*stairs.run_m
            x[[0, 3]] -= .033
            x[[1, 2]] += .010
            z = [stairs.surfaces[j].z+RADIUS for j in ids]
            if stairs.run_m is not None:
                for leg, sid in enumerate(ids):
                    s = stairs.surfaces[sid]
                    if min(x[leg]-s.xmin, s.xmax-x[leg], y[leg]-s.ymin, s.ymax-y[leg]) < .042:
                        raise RuntimeError('LiDAR: insufficient edge clearance for landing')
            yield np.column_stack((x, y, z)), ids

    def _plan(self):
        stations = list(self._stations())
        times, poses = [250], [np.r_[self.base, self.rpy]]
        clock = times[0]
        for feet, ids in stations[1:]:
            rise_first = 2 <= ids[0] and ids[2] <= self.stairs.steps
            level = ids[0]
            middle = 3 <= level <= self.stairs.steps
            crawl = self.crawl
            walk = self.gait == 'dynamic-walk' or (self.gait == 'auto' and not middle and not crawl)
            speed = min(self.speed, .15 if crawl else .30)
            if not middle:
                speed = min(speed, .20)
            stride_m = self.stairs.run_m if middle and self.stairs.run_m is not None else .2
            period = int(np.ceil(stride_m/speed/self.dt/4))*4
            duty = np.clip(self.prior['duty'], .58, .65)
            pairs = [(0, 3), (1, 2)]
            if crawl:
                pairs = [(3,), (0,), (2,), (1,)] if rise_first else [(0,), (3,), (1,), (2,)]
                if ids[2] == self.stairs.steps:
                    pairs = [(0,), (3,), (2,), (1,)]
            for j, legs in enumerate(pairs):
                stride = period//len(pairs)
                center = clock + j*stride + stride//2
                half = min(57, round(stride*.33)) if crawl else round(stride*np.clip(1.-duty-.077, .30, .35))
                if not crawl and speed <= .21:
                    half = min(half, round(.30*stride))
                if walk:
                    half = min(78, round(.31*stride))
                    for k, leg in enumerate(legs[::-1] if speed < .19 else legs):
                        t = center + round((k-.5)*.26*stride)
                        self.transfers.append(Transfer(t-half, t+half, (leg,), ids, feet))
                else:
                    self.transfers.append(Transfer(center-half, center+half, legs, ids, feet))
            clock += period
            times.append(clock)
            rise = feet[0, 2]-feet[2, 2]
            pitch = -min(.76, np.arctan2(rise, feet[0, 0]-feet[2, 0]))
            pos = feet.mean(axis=0)
            pos[2] += .36 if rise else .383
            if walk and middle:
                pos[2] -= .016
            if crawl:
                pos[2] -= .010 if rise else .005
                pos[0] += .022 if rise < .3 else .008
            # COM bias normal to the diagonal line of support
            pos[1] -= .010 if rise else 0.
            poses.append(np.r_[pos, 0., pitch, 0.])
        self._compile(times, poses)

    def _compile(self, times, poses):
        clock = times[-1]
        self.boundaries = times
        self.stop = clock
        n = clock + self.nodes[-1] + 2
        zero = np.zeros(6)
        bc = [(1, zero), (2, zero)]
        # At the end of a partial scan preserve the incoming velocity.
        # Braking to a stop at each frontier would overextend the rear leg.
        terminal = bc
        if not self.stairs.landing_seen:
            rate = (poses[-1]-poses[-2])/((times[-1]-times[-2])*self.dt)
            terminal = [(1, rate), (2, zero)]
        body = make_interp_spline(np.array(times)*self.dt, poses, k=5, bc_type=(bc, terminal))
        t = np.clip(np.arange(n), times[0], clock)*self.dt
        self.pose, self.velocity, self.accel = [body(t, nu=j) for j in range(3)]
        self.rotations = Rotation.from_euler('xyz', self.pose[:, 3:]).as_matrix()
        # Euler rate to world angular velocity, including the convective term.
        self.velocity[1:-1, 3:] = Rotation.from_matrix(
            self.rotations[2:] @ self.rotations[:-2].transpose(0, 2, 1)).as_rotvec()/(2*self.dt)
        self.accel[:, 3:] = np.gradient(self.velocity[:, 3:], self.dt, axis=0)
        self.path = np.broadcast_to(self.feet, (n, 4, 3)).copy()
        self.v = np.zeros_like(self.path)
        self.a = np.zeros_like(self.path)
        self.support = np.ones((n, 4), bool)
        self.loads = np.ones((n, 4))
        self.sid = np.zeros((n, 4), int)
        for tr in self.transfers:
            start, end = tr.start, tr.end
            ramp = min(45, max(15, round((end-start)*.25)))
            w = np.array([blend(u)[0] for u in np.arange(ramp)/ramp])
            for leg in tr.legs:
                self.support[start:end, leg] = False
                self.loads[start:end, leg] = 0.
                self.loads[start-ramp:start, leg] = .004+.996*w[::-1]
                self.loads[end:end+ramp, leg] = .01+.99*w
                self.sid[end:, leg] = tr.ids[leg]
                self.path[end:, leg] = tr.goal[leg]
                self._set_arc(tr, leg, self.path[start, leg])

    def extend(self, stairs, model):
        """Extend the preview at the same clock tick. Keep the airborne arcs intact."""
        from scipy.interpolate import BPoly

        i = self.index
        committed = max(self.sid[i].max(), max((tr.ids[k] for k, tr in self.active.items()), default=0))
        if (stairs.steps < self.stairs.steps or (self.stairs.landing_seen and not stairs.landing_seen)
                or stairs.surfaces[:committed+1] != self.stairs.surfaces[:committed+1]):
            raise RuntimeError('LiDAR: extension would change a committed tread')
        state = [a[i].copy() for a in (self.pose, self.velocity, self.accel)]
        active = [(leg, tr, self.path[i:tr.end, leg], self.v[i:tr.end, leg], self.a[i:tr.end, leg])
                  for leg, tr in self.active.items() if i < tr.end]
        self.set_geometry(stairs, model)
        self.transfers.clear()
        self._plan()
        for leg, tr, pos, vel, acc in active:
            self.path[i:tr.end, leg] = pos
            self.v[i:tr.end, leg] = vel
            self.a[i:tr.end, leg] = acc
        # Match value, rate and acceleration of the previous body spline and
        # decay only the difference to zero over the next 300 ms.
        end = min(i+150, self.stop)
        arrays = self.pose, self.velocity, self.accel
        delta = [value-a[i] for value, a in zip(state, arrays)]
        correction = BPoly.from_derivatives([0., (end-i)*self.dt], [delta, np.zeros((3, 6))])
        for j, arr in enumerate(arrays):
            arr[i:end] += correction(np.arange(end-i)*self.dt, nu=j)
        self.rotations[i:end] = Rotation.from_euler('xyz', self.pose[i:end, 3:]).as_matrix()
        if self.check_model is not None:
            self._validate_path(i)

    def _valid(self, i):
        return self._clear_configuration(self.pose[i, :3], self.pose[i, 3:], self.path[i])

    def _change_landing(self, index, leg, x):
        tr = self.transfers[index]
        tr.goal[leg, 0] = x
        self._set_arc(tr, leg, self.path[tr.start-1, leg])
        # A change also moves the anchor and the next arc's lift-off.
        for nxt in self.transfers[index+1:]:
            if leg in nxt.legs:
                self.path[tr.end:nxt.start, leg] = tr.goal[leg]
                self._set_arc(nxt, leg, tr.goal[leg])
                return
        self.path[tr.end:, leg] = tr.goal[leg]

    def _search(self, i):
        # Each limb has its own last/current landing. Try small offsets in a
        # four-landing beam, preserving already feasible support and IK.
        recent = {}
        for j, tr in enumerate(self.transfers):
            if tr.start > i:
                break
            for leg in tr.legs:
                recent[leg] = j
        choices = []
        for leg, j in recent.items():
            tr = self.transfers[j]
            sid = tr.ids[leg]
            if not 0 < sid <= self.stairs.steps:
                continue
            surf = self.stairs.surfaces[sid]
            center = (surf.xmin+surf.xmax)/2
            choices.append((j, leg, tr.goal[leg, 0], center))
        if not choices:
            return False
        lo = min(self.transfers[j].start for j, *_ in choices)
        hi = min(self.stop, i+100)
        samples = list(range(lo, hi, 10)) + [i]
        def apply(xs):
            for (j, leg, x, _), value in zip(choices, xs):
                if self.transfers[j].goal[leg, 0] != value:
                    self._change_landing(j, leg, value)
        beam = [(0., tuple(x for _, _, x, _ in choices))]
        for k, (_, _, x, center) in enumerate(choices):
            candidates = []
            for _, xs in beam:
                for v in [x, center, center-.02, center+.02, center-.04, center+.04]:
                    trial = xs[:k]+(v,)+xs[k+1:]
                    apply(trial)
                    penalty = sum((pos-c[2])**2 for pos, c in zip(trial, choices))
                    score = sum(not self._valid(t) for t in samples) + penalty
                    candidates.append((score, trial))
            beam = sorted(candidates)[:8]
            if beam[0][0] < 1.:
                apply(beam[0][1])
                return True
        return False

    def _validate_path(self, start=0):
        # Sample every 20 ms, including transfers with no swinging foot.
        # The actual plant still checks collisions every 2 ms.
        for i in range(start, self.stop+1, 10):
            if not self._valid(i):
                if not self._search(i):
                    raise RuntimeError(f'no collision-free IK path at {i*self.dt:.3f}s')
                self.replans += 1

    def _set_arc(self, tr, leg, start):
        section = slice(tr.start, tr.end)
        samples = tr.end-tr.start
        # A small touchdown preload compensates for compliance and tracking
        # lag on risers. The stationary target remains the mapped surface.
        goal = tr.goal[leg].copy()
        if not self.crawl and goal[2]-start[2] > .05:
            goal[2] -= .0015
        arc = swing(start, goal, np.arange(samples)/samples, samples*self.dt)
        self.path[section, leg], self.v[section, leg], self.a[section, leg] = arc

    def landings(self):
        for leg, tr in self.active.items():
            if self.index >= tr.start+.7*(tr.end-tr.start):
                yield leg, int(tr.ids[leg]), tr.goal[leg]

    def correct_height(self, stairs, model, sid):
        self.set_geometry(stairs, model)
        z = stairs.surfaces[sid].z + RADIUS
        for leg in range(4):
            self.path[(self.sid[:, leg] == sid) & self.support[:, leg], leg, 2] = z
        for tr in self.transfers:
            for leg in tr.legs:
                if tr.ids[leg] == sid:
                    tr.goal[leg, 2] = z
                if tr.start >= self.index and (tr.ids[leg] == sid or self.sid[tr.start, leg] == sid):
                    self._set_arc(tr, leg, self.path[tr.start-1, leg])

    def _resume_crawl(self, station):
        """Rejoin at the same four-foot station, preserving the current body state."""
        from scipy.interpolate import BPoly

        i = self.index
        state = [a[i].copy() for a in (self.pose, self.velocity, self.accel)]
        self.crawl = self.fallback_used = True
        self.fallback_pending = False
        self.gait = 'continuous-crawl'
        self.transfers.clear()
        self._plan()
        self.index = start = self.boundaries[station]
        self.pending = next(j for j, tr in enumerate(self.transfers) if tr.start > start)
        # All station headings after the approach are zero. Join over a
        # fraction of the next step, then use the slower reference unchanged.
        end = start + 150
        arrays = self.pose, self.velocity, self.accel
        curve = BPoly.from_derivatives([0., (end-start)*self.dt],
                                       [state, [a[end] for a in arrays]])
        t = np.arange(end-start)*self.dt
        for j, values in enumerate(arrays):
            values[start:end] = curve(t, nu=j)
        self.rotations[start:end] = Rotation.from_euler('xyz', self.pose[start:end, 3:]).as_matrix()
        if self.check_model is not None:
            self._validate_path(start)

    def _advance(self, feet, support_ids, force):
        i = self.index
        self.confirm = np.where(force >= 6., self.confirm+1, 0)
        for leg, tr in list(self.active.items()):
            if i < tr.start+.70*(tr.end-tr.start):
                continue
            close = np.linalg.norm(feet[leg, :2]-tr.goal[leg, :2]) < .035
            if close and force[leg] >= 1. and feet[leg, 2] > tr.goal[leg, 2]+.005:
                self.early[leg] = True
            if i >= tr.end and self.confirm[leg] >= 3 and close and support_ids[leg] == tr.ids[leg]:
                del self.active[leg]
                self.early[leg] = False
            elif i > tr.end+85:
                raise RuntimeError(f'landing timeout on leg {leg}, expected {tr.ids[leg]}')
        # Suspend progression during a sustained loss on a fully loaded
        # support. Do not advance to the next release until contact returns.
        critical = (self.loads[i] >= .95) & (force < 1.) & (self.missing >= 5)
        if np.any(critical):
            self.recovery_ticks += 1
            self.delayed_ticks += 1
            if self.recovery_ticks >= 10 and not self.crawl:
                self.fallback_pending = True
            if self.recovery_ticks > 60:
                raise RuntimeError("support recovery timeout")
            return max(i-1, 0)
        self.recovery_ticks = 0
        if (self.fallback_pending and not self.active and i in self.boundaries[1:-1]
                and np.all(self.confirm >= 3) and np.all(support_ids == self.sid[i])):
            self._resume_crawl(self.boundaries.index(i))
            i = self.index
        if self.pending < len(self.transfers):
            tr = self.transfers[self.pending]
            if i == tr.start:
                # Never release the next diagonal until the other one has load.
                keep = self.support[i]
                stable = (self.confirm >= 3) & (support_ids == self.sid[i])
                ready = np.all(stable[keep]) and np.all(force[list(tr.legs)] < self.release_force)
                if not ready:
                    self.wait += 1
                    self.delayed_ticks += 1
                    if self.wait > 60:
                        raise RuntimeError(f'support unavailable before {tr.legs}')
                    return i-1
                self.wait = 0
                for leg in tr.legs:
                    self.active[leg] = tr
                    self._set_arc(tr, leg, feet[leg])
                self.pending += 1
        self.index = min(i+1, self.stop)
        return i

    def update(self, time, feet, base_pos, support_ids, support_force=None):
        if self.index+self.nodes[-1] >= self.stop and not self.stairs.landing_seen and not getattr(self, "braking", False):
            raise RuntimeError('LiDAR: end of observed flight, no confirmed platform')
        force = np.asarray(support_force)
        i = self._advance(feet, np.asarray(support_ids), force)
        indices = i+self.nodes
        preview = indices[:-1]
        positions = self.path[preview]
        positions[0, self.support[i]] = feet[self.support[i]]
        stance = self.support[preview]
        loading = self.loads[preview]
        targets, vel, acc = self.path[i].copy(), self.v[i].copy(), self.a[i].copy()
        for leg in np.flatnonzero(self.early):
            stance[0, leg] = True
            loading[0, leg] = max(.06, loading[0, leg])
            targets[leg] = positions[0, leg] = feet[leg]
            vel[leg] = acc[leg] = 0.
        self.missing = np.where(stance[0] & (force < 1.), self.missing+1, 0)
        for leg in np.flatnonzero(self.missing >= 6):
            # Seek a late tread without allocating a full share of the weight.
            targets[leg, 2] -= min(.025, .0005*self.missing[leg])
            loading[0, leg] = min(.18, loading[0, leg])
            if self.missing[leg] == 6:
                self.recoveries += 1
        if self.recovery_ticks:
            vel[:] = acc[:] = 0.
        if self.wait:
            loading[0, self.missing > 0] = .15
        moving = np.flatnonzero(~stance[0])
        self.phase = 'stand' if i == self.stop else 'swing' if len(moving) else 'transfer'
        self.leg = int(moving[0]) if len(moving) else -1
        self.target_id = int(self.active[self.leg].ids[self.leg]) if len(moving) else -1
        return DynamicReference(self.pose[i, :3], self.rotations[i], self.velocity[i],
                        targets, vel, acc, stance[0], positions, stance,
                        i == self.stop, self.phase, self.leg, self.target_id,
                        loading[0], self.accel[i], loading, self.loads[i],
                        self.pose[indices], self.rotations[indices], self.velocity[indices])
