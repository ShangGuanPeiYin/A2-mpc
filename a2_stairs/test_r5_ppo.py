"""Shared actor transfer, task balancing and deterministic PPO replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from . import ppo as r4
    from .r5_ppo import BASE_DIM, HYPER, OBS_DIM, PPO, TASK_BITS, TASKS, UP, load_policy, task_stats


@unittest.skipIf(torch is None, 'optional training dependency torch unavailable')
class R5PPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def observations(self, n=10):
        x = torch.randn(n, OBS_DIM)
        x[:, TASK_BITS] = torch.eye(len(TASKS))[torch.arange(n) % len(TASKS)]
        return x

    def test_neutral_and_up_only_transfer(self):
        x = self.observations()
        self.assertEqual(PPO().actor(x).count_nonzero().item(), 0)
        old = r4.PPO()
        with torch.no_grad():
            old.actor.center.uniform_(-.2, .2)
            old.actor.scale.uniform_(.1, 1.)
            old.actor.layers[-1].weight.normal_()
            old.actor.layers[-1].bias[-2:] = torch.tensor([5.53, 4.80])
        source = self.root/'old.pt'
        old.save(source, {})
        model = PPO(init_r4=source)
        path = self.root/'r5.pt'
        model.save(path, {})
        policy = load_policy(path)
        expected = r4.load_policy(source)
        for obs in x:
            if obs[TASK_BITS][UP]:
                np.testing.assert_array_equal(policy(obs), expected(obs[:BASE_DIM]))
            else:
                np.testing.assert_array_equal(policy(obs), np.zeros(5))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            load_policy(source)
        with self.assertRaisesRegex(ValueError, 'one-hot'):
            policy(torch.zeros(OBS_DIM))

    def test_selected_value_head(self):
        net = PPO().critic
        with torch.no_grad():
            net.heads.weight.zero_()
            net.heads.bias.copy_(torch.arange(len(TASKS)))
        x = self.observations()
        torch.testing.assert_close(net(x), x[:, TASK_BITS].argmax(-1).float())

    def test_task_loss_invariant_to_episode_duration_and_scale(self):
        x = self.observations(222)
        x[:2, TASK_BITS] = torch.eye(5)[0]
        x[2:221, TASK_BITS] = torch.eye(5)[UP]
        x[-1, TASK_BITS] = torch.eye(5)[1]
        adv = torch.ones(len(x))
        adv[:2] = torch.tensor([-1., 3.])
        returns = torch.ones(len(x))
        returns[2:221] = -100.
        weights, normalized, scales, counts = task_stats(x, adv, returns)
        torch.testing.assert_close(weights[:2].sum(), torch.tensor(1./3))
        torch.testing.assert_close(weights[2:221].sum(), torch.tensor(1./3))
        torch.testing.assert_close(weights[-1], torch.tensor(1./3))
        self.assertEqual(counts.tolist(), [2., 1., 0., 219., 0.])
        self.assertEqual(scales.tolist(), [1., 1., 1., 100., 1.])
        self.assertEqual(normalized[2:].count_nonzero().item(), 0)
        self.assertEqual(normalized[:2].tolist(), [-1., 1.])

    def test_terminal_gae_and_reproducible_update(self):
        p = PPO()

        def update(model):
            episodes = []
            for index in range(len(TASKS)):
                x = self.observations(index*4+3)
                x[:, TASK_BITS] = torch.eye(5)[index]
                raw = model.sample(x)
                reward = torch.randn(len(x))
                episode = model.rollout(x, raw, reward)
                _, _, logp, values, adv, returns = episode
                expected = torch.distributions.Normal(model.actor(x), HYPER['std'])
                torch.testing.assert_close(logp, expected.log_prob(torch.tensor(raw)).sum(-1))
                torch.testing.assert_close(returns[-1], reward[-1])
                torch.testing.assert_close(adv[-1], reward[-1]-values[-1])
                episodes.append(episode)
            report = model.update(episodes)
            self.assertGreater(report['actor_delta'], 0.)
            self.assertTrue(all(x > 0 for x in report['actor_grad_rms']))
            return report

        update(p)
        path = self.root/'checkpoint.pt'
        p.save(path, {'update': 1})
        expected = update(p)
        restored = PPO()
        self.assertEqual(restored.restore(path), {'update': 1})
        self.assertEqual(update(restored), expected)
        for left, right in zip(p.params, restored.params):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
