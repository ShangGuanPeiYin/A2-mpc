import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .tuning_reward import calibrate, integrate
from .eval_tuning import CASES, digest, required

try:
    import torch
except ModuleNotFoundError:
    torch = None


class RewardTest(unittest.TestCase):
    def trajectory(self, n):
        m = dict(time=.002*(np.arange(n)+1), stance=np.ones((n, 4), bool),
                 loads=np.ones((n, 4)), force=np.full((n, 4), 16.), pose=np.zeros((n, 7)))
        t = dict(alpha=np.ones(((n+49)//50, 3)))
        summary = dict(goal_x_m=1., success=False, reason='simulation time limit')
        return m, t, summary

    def test_loss_progress_terminal(self):
        m, t, summary = self.trajectory(73)
        m['pose'][:, 0] = np.r_[.5, .25, .5, np.full(70, .5)]
        m['force'][30] = 0.
        result = integrate(m, t, summary, np.zeros((73, 5)), np.ones(5), start_x=0.)
        terms = dict(zip(result['names'], result['terms'].T))
        np.testing.assert_array_equal(terms['loss'], [-2., 0.])
        np.testing.assert_allclose(terms['low_force'], [-.016, 0.])
        np.testing.assert_allclose(result['rewards'], [-1.016, -2.])
        np.testing.assert_allclose(result['longest_loss_s'], .002)
        np.testing.assert_allclose(result['loss_events_s'], [[.060, .062]])
        summary.update(success=True, reason='summit')
        reward = integrate(m, t, summary, np.zeros((73, 5)), np.ones(5), start_x=0.)
        self.assertEqual(reward['rewards'][-1], 5.)

    def test_low_force_mask_and_decision_boundary(self):
        m, t, summary = self.trajectory(51)
        m['force'][50] = [8., 0., 0., 16.]
        m['loads'][50, :2] = [.5, .499]
        m['stance'][50, 2] = False
        result = integrate(m, t, summary, np.zeros((51, 5)), np.ones(5))
        terms = dict(zip(result['names'], result['terms'].T))
        np.testing.assert_allclose(terms['low_force'], [0., -.001])
        np.testing.assert_array_equal(terms['loss'], [0., 0.])

    def test_nonfinite_contact_data(self):
        for field, value in (('loads', np.nan), ('force', np.inf)):
            with self.subTest(field=field):
                m, t, summary = self.trajectory(51)
                m[field][-1, 3] = value
                with self.assertRaisesRegex(ValueError, 'nonfinite contact'):
                    integrate(m, t, summary, np.zeros((51, 5)), np.ones(5))

    def test_reject_broadcastable_contact_shapes(self):
        for field in ('stance', 'loads', 'force'):
            with self.subTest(field=field):
                m, t, summary = self.trajectory(51)
                m[field] = m[field][:, :1]
                with self.assertRaisesRegex(ValueError, 'contact arrays of shape'):
                    integrate(m, t, summary, np.zeros((51, 5)), np.ones(5))

    def test_regularization_and_bounds(self):
        n = 230*50
        m, t, summary = self.trajectory(n)
        raw = np.zeros((n, 5))
        t['alpha'][:] = [1.25, 1., .5]
        result = integrate(m, t, summary, raw, np.ones(5))
        totals = dict(zip(result['names'], result['terms'].sum(0)))
        self.assertAlmostEqual(totals['offset'], -.244, places=3)
        self.assertAlmostEqual(totals['delta'], -.02*(np.log(1.25)**2 + np.log(.5)**2))
        t['alpha'][0, 0] = 2.
        integrate(m, t, summary, raw, np.ones(5))
        for invalid in (.499, 2.001):
            t['alpha'][0, 0] = invalid
            with self.assertRaises(ValueError):
                integrate(m, t, summary, raw, np.ones(5))

    def test_nonfinite_and_missing_decision(self):
        m, t, summary = self.trajectory(51)
        raw = np.zeros((51, 5))
        self.assertTrue(np.all(calibrate(raw) > 0))
        raw[0, 0] = np.nan
        with self.assertRaises(ValueError):
            integrate(m, t, summary, raw, np.ones(5))
        t['alpha'] = t['alpha'][:1]
        with self.assertRaises(ValueError):
            integrate(m, t, summary, np.zeros_like(raw), np.ones(5))

    def test_schedule(self):
        self.assertEqual(required(0), ('nominal',))
        self.assertEqual(required(3), ('nominal', 'mu0.35'))
        self.assertEqual(set(required(6)), set(CASES))


@unittest.skipIf(torch is None, 'optional training dependency torch unavailable')
class PPOTest(unittest.TestCase):
    def test_reject_r1(self):
        from .ppo import HYPER, VERSION, PPO
        self.assertEqual(VERSION, 'a2-v3-156-height-rp-xy-10hz-r2')
        self.assertEqual(HYPER['std'], .25)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'r1.pt'
            torch.save(dict(version='a2-v3-156-height-rp-xy-10hz-r1', hyper=HYPER), path)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                PPO().restore(path)

    def test_terminal_gae(self):
        from .ppo import gae
        out = gae(torch.tensor([1., 2.]), torch.tensor([.5, 1.]))
        np.testing.assert_allclose(out, [.5+.99+.99*.95, 1.])

    def test_fit_discrete_and_history(self):
        from .ppo import normalization
        x = np.zeros((2, 156))
        x[0, :-52] = 1000.
        x[:, -52] = [1., 3.]
        x[:, -1] = 1.
        x[:, -52+13] = 1.
        mean, std = normalization(x)
        np.testing.assert_allclose(mean[::52], 2.)
        np.testing.assert_allclose(mean[13::52], 0.)
        np.testing.assert_allclose(std[13::52], 1.)

    def test_resume_replays_next_update(self):
        from .ppo import PPO, load_policy
        torch.manual_seed(12)
        agent = PPO()
        obs = np.random.default_rng(13).normal(size=(7, 156))
        obs[:, -1] = 1.
        agent.calibrate(obs)

        def update(trainer):
            actions = np.stack([trainer.sample(x) for x in obs])
            sample = trainer.rollout(obs, actions, np.arange(7, dtype=float))
            report = trainer.update([sample])
            self.assertEqual(report['optimizer_steps'], 4)
            return actions

        update(agent)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'checkpoint.pt'
            agent.save(f, dict(updates=1))
            expected = load_policy(f)(obs[0])
            actions = update(agent)
            copy = PPO()
            self.assertEqual(copy.restore(f)['updates'], 1)
            np.testing.assert_array_equal(copy.actor(torch.tensor(obs[0]).float()).detach(), expected)
            np.testing.assert_array_equal(update(copy), actions)
            for actual, reference in zip(copy.params, agent.params):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def make_training(self, out, mode='full', device='cpu', resume=None):
        from .ppo import PPO
        from .train_tuning import Training
        from .tuning_reward import FIELDS
        out.mkdir()
        cfg = SimpleNamespace(out=out, mode=mode, seed=0, eval_every=10, stage_updates=10000,
                              max_steps=900, disk_mb=2048, wall_seconds=100, resume=resume)
        train = Training(cfg)
        train.ppo = PPO(device)
        if resume:
            train.restore()
        else:
            train.scales = np.ones(len(FIELDS))
        return train

    def test_stage1_warmstart_and_resume(self):
        from .ppo import read_checkpoint
        with tempfile.TemporaryDirectory() as d:
            train = self.make_training(Path(d)/'run')
            self.assertFalse(train.stage1_warmstart_applied)
            bias = train.ppo.actor.layers[-1].bias
            with torch.no_grad():
                bias.copy_(torch.tensor([.1, -.2, .3]))
                expected = bias + torch.tensor([.67, 0., -1.25])
            train.save()
            frozen = digest(train.checkpoint)
            folder = train.out/'check-000000'
            (folder/'nominal').mkdir(parents=True)
            row = dict(policy_decisions=7, runtime_error=False, policy_active=True, policy_pass=True)
            result = dict(cases=dict(nominal=row), passed=True, checkpoint_sha256=frozen)
            (folder/'validation.json').write_text(json.dumps(result))
            with patch('subprocess.Popen') as proc, patch.object(train, 'status'):
                proc.return_value.__enter__.return_value.wait.return_value = 0
                train.evaluate()
            self.assertEqual(digest(folder/'passed.pt'), frozen)
            self.assertEqual(digest(train.out/'last_evaluated.pt'), frozen)
            self.assertEqual(train.stage, 1)
            self.assertTrue(train.stage1_warmstart_applied)
            torch.testing.assert_close(bias, expected, rtol=0, atol=0)
            event = json.loads((train.out/'events.jsonl').read_text())
            self.assertEqual(event['event'], 'stage1_warmstart')
            self.assertEqual(event['bias_delta'], [.67, 0., -1.25])

            resumed = self.make_training(Path(d)/'resumed', device='cpu:0', resume=train.checkpoint)
            self.assertEqual(resumed.stage, 1)
            self.assertTrue(resumed.stage1_warmstart_applied)
            self.assertNotIn('stage1_warmstart_applied', resumed.contract)
            # Replay the same transition to exercise the persisted guard independently of stage.
            resumed.stage = 0
            resumed.advance_stage()
            for actor in (resumed.ppo.actor, resumed.ppo.fit_actor):
                torch.testing.assert_close(actor.layers[-1].bias, expected, rtol=0, atol=0)
            self.assertFalse((resumed.out/'events.jsonl').exists())

            state = read_checkpoint(train.checkpoint)
            del state['metadata']['stage1_warmstart_applied']
            legacy = Path(d)/'legacy.pt'
            torch.save(state, legacy)
            old = self.make_training(Path(d)/'legacy', resume=legacy)
            self.assertFalse(old.stage1_warmstart_applied)
            old.advance_stage()
            torch.testing.assert_close(old.ppo.actor.layers[-1].bias, expected, rtol=0, atol=0)

    def test_stage1_warmstart_ppo_ratio(self):
        from .ppo import HYPER
        torch.manual_seed(12)
        with tempfile.TemporaryDirectory() as d:
            # Use a device-local training copy even on CPU.
            train = self.make_training(Path(d)/'run', mode='smoke', device='cpu:0')
            agent = train.ppo
            self.assertIsNot(agent.actor, agent.fit_actor)
            train.advance_stage()
            for actor in (agent.actor, agent.fit_actor):
                torch.testing.assert_close(actor.layers[-1].bias, torch.tensor([.67, 0., -1.25]),
                                           rtol=0, atol=0)
            obs = np.random.default_rng(13).normal(size=(7, 156))
            actions = np.stack([agent.sample(x) for x in obs])
            batch = agent.rollout(obs, actions, np.arange(7, dtype=float))
            x, u, old_logp = batch[:3]
            with torch.no_grad():
                dist = torch.distributions.Normal(agent.fit_actor(x), HYPER['std'])
                ratio = (dist.log_prob(u).sum(-1) - old_logp).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0, atol=1.e-6)
            report = agent.update([batch])
            self.assertTrue(np.isfinite(list(report.values())).all())
            self.assertGreater(report['actor_delta'], 0.)
            self.assertTrue(all(torch.isfinite(p).all() for p in agent.params))
            for state in agent.optim.state.values():
                self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))

    def test_reservation_and_event(self):
        from .train_tuning import StopBudget, preserve_event
        with tempfile.TemporaryDirectory() as d:
            train = self.make_training(Path(d)/'run')
            path = train.out
            train.reserve(2)
            train.steps = 451
            with self.assertRaises(StopBudget):
                train.reserve(1)
            n = 501
            f = np.ones((n, 4))
            f[220] = 0.
            np.savez(path/'motion.npz', time=(np.arange(n)+1)*.002, force=f, loads=np.ones_like(f),
                     stance=np.ones_like(f, bool), pose=f, vel=f, target=f, cmd=f, tau=f)
            np.savez(path/'tuning.npz', **{k: f for k in (
                'time', 'base_rot', 'slip_speed', 'effective', 'mpc_force', 'wbc_force',
                'foot_velocity', 'foot_error', 'torque_margin', 'obs', 'raw', 'alpha',
                'applied_time', 'solve_id')})
            preserve_event(path, path/'event.npz')
            with np.load(path/'event.npz') as event:
                self.assertEqual(len(event['force']), 201)
                self.assertEqual(event['event_s'], .442)
