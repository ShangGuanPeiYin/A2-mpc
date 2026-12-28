"""Policy hooks and episode measurements for flat and reverse-descent tasks.

The existing simulators own all state prediction, planning, actuation and physics.
Only their predicted state and contact feedback go to the policy. Post-step
measurements below are used for scoring, never as extra controller inputs.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from . import auto_run, down_run, flat
from .metrics import MotionTrace
from .model import FRICTION
from .tuning import Tuner


class Rollout:
    def __init__(self, task, friction, policy, source):
        if not np.isfinite(friction) or friction <= 0:
            raise ValueError('friction must be finite and positive')
        self.friction = friction
        self.task = task
        self.tuner = Tuner(policy, source=str(source), task=task)
        self.trace = MotionTrace()
        self.controllers = []
        self.times = []
        self.update_times = []
        self.residuals = []
        self.collision = False
        self.runtime_error = False

    def bind(self, plant, foot_index):
        self.plant, self.foot_index = plant, foot_index
        if self.friction != FRICTION:
            plant.geom_friction[:, 0] = self.friction
        self.support_force = np.zeros(4)
        self.tangent_speed = np.zeros(4)
        self.jac = np.empty((3, plant.nv))
        self.wrench = np.empty(6)

    def compute(self, state, ref, predicted_load, mpc):
        self.mpc = mpc
        if mpc not in self.controllers:
            self.controllers.append(mpc)
        n, u, r = len(mpc.times), len(mpc.updates), len(mpc.residuals)
        forces = self.tuner.compute(state, ref, predicted_load, mpc)
        self.times.extend(mpc.times[n:])
        self.update_times.extend(mpc.updates[u:])
        self.residuals.extend(mpc.residuals[r:])
        return forces

    def record(self, data, ref, wbc, command, torque, elapsed):
        self.support_force.fill(0.)
        self.tangent_speed.fill(0.)
        for index, contact in enumerate(data.contact):
            foot = contact.geom1 if contact.geom1 in self.foot_index else contact.geom2
            mujoco.mj_contactForce(self.plant, data, index, self.wrench)
            if foot not in self.foot_index:
                self.collision |= bool(self.wrench[0] > 1.e-4)
                continue
            leg = self.foot_index[foot]
            if self.wrench[0] < 1. or self.wrench[0] <= self.support_force[leg]:
                continue
            self.support_force[leg] = self.wrench[0]
            # Evaluate the contact point, including the rolling foot sphere.
            mujoco.mj_jac(self.plant, data, self.jac, None, contact.pos, self.plant.geom_bodyid[foot])
            v = self.jac @ data.qvel
            normal = contact.frame[:3]
            self.tangent_speed[leg] = np.linalg.norm(v - normal*np.dot(v, normal))
        self.tuner.record(data, ref, self, self.mpc, wbc)
        # FlatPlan has no separate loading ramp. Keep a uniform six-column
        # command trace when an automatic route changes MPC implementations.
        cmd = np.zeros(6)
        cmd[:len(ref.base_vel)] = ref.base_vel
        target = SimpleNamespace(base_pos=ref.base_pos, base_vel=cmd, stance=ref.stance,
                                 scheduled_loading=getattr(ref, 'scheduled_loading', ref.loading))
        self.trace.append(data, target, self, elapsed, command, torque)

    def failed(self, reason):
        # These are physical terminations. Solver errors must never enter PPO.
        self.runtime_error = reason not in ('unconfirmed landing at stride boundary',
                                            'persistent support loss in descent',
                                            'unstable transfer', 'floor contacts not confirmed')

    def finish(self, folder, summary):
        if not self.trace.frames:
            raise RuntimeError('motion episode produced no physical samples: '+summary['reason'])
        # In auto mode both MPCs contribute to the same trajectory clock.
        stats = SimpleNamespace(model=self.plant, failures=sum(m.failures for m in self.controllers),
                                times=self.times, updates=self.update_times, residuals=self.residuals)
        summary.update(self.trace.finish(folder, stats))
        summary.update(runtime_error=self.runtime_error,
                       sim_time_s=self.trace.frames[-1][0],
                       peak_joint_torque_Nm=float(np.max(np.abs([row[8] for row in self.trace.frames]))))
        self.tuner.finish(folder, summary, False, stats)
        return self.tuner.summary


def flat_episode(task, options, rollout):
    commands = options.pop('commands', None)
    if commands is None:
        names = options.pop('directions', ['turn'] if task == 'turn' else ['front'])
        speed = options.pop('speed', .15)
        rate = options.pop('yaw_rate', 0. if task == 'walk' else .35)
        commands = flat.route(names, speed, options.pop('half_steps', 6), rate)
    if options:
        raise ValueError(f'unknown flat options: {sorted(options)}')
    plan = flat.FlatPlan(commands)
    moving, turning = np.any(plan.v), np.any(plan.w)
    if (moving, turning) != (task != 'turn', task != 'walk'):
        raise ValueError('task and velocity commands disagree')
    trajectory = flat.simulate(commands, rollout=rollout)
    metrics = flat.metrics(trajectory)
    error = abs(metrics['end_yaw_deg']-np.degrees(plan.yaw[-1]))
    fell = trajectory[-1, 3] < .32
    # Match the regression targets in test_flat, including turn-in-place drift.
    success = bool(not (fell or rollout.collision)
                   and metrics['max_error_mm'] < (10 if task == 'turn' else 60)
                   and metrics['end_error_mm'] < 10 and metrics['max_tilt_deg'] < 2
                   and metrics['stop_speed'] < .02 and error < 1.)
    reason = ('fell' if fell else 'collision' if rollout.collision else
              'reached' if success else 'tracking error')
    return dict(success=success, reason=reason, yaw_error_deg=error, **metrics)


def descent_episode(options, folder, rollout):
    steps = options.pop('steps', 3)
    rise = options.pop('rise', .15)
    seed = options.pop('seed', 2026)
    heights = ([rise]*steps if rise is not None else
               np.random.default_rng(seed).uniform(.1, .23, steps).tolist())
    solid = options.pop('solid', False)
    lidar_seed = options.pop('lidar_seed', 42)
    automatic = options.pop('auto', False)
    gait = options.pop('gait', 'crawl')
    if options or gait not in ('crawl', 'trot', 'step-trot'):
        raise ValueError('invalid reverse descent options')
    if automatic:
        result = auto_run.simulate(heights, solid, folder, seed=lidar_seed, rollout=rollout)
    else:
        result = down_run.simulate(heights, solid, folder, seed=lidar_seed, gait=gait, rollout=rollout)
    return dict(success=result['completed'], **result)


def run_motion(task, options, policy, source, folder):
    if task not in ('walk', 'turn', 'arc', 'down'):
        raise ValueError(f'unknown motion task {task}')
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder/'settings.json').write_text(json.dumps(dict(task=task, options=options), allow_nan=False)+'\n')
    options = dict(options)
    rollout = Rollout(task, options.pop('friction', FRICTION), policy, source)
    if task == 'down':
        summary = descent_episode(options, folder, rollout)
    else:
        summary = flat_episode(task, options, rollout)
    return rollout.finish(folder, summary)
