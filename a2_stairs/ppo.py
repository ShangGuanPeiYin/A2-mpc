"""Low dimensional Gaussian PPO. Rollouts and portable checkpoint inference use CPU."""
import copy
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

VERSION = 'a2-v3-156-height-rp-xy-10hz-r2'
HYPER = dict(std=.25, gamma=.99, gae_lambda=.95, clip=.2, lr=.0003, epochs=4, minibatch=64)


def normalization(obs):
    # The newest frame occurs exactly once per decision. Never fit to copied padding.
    latest = obs[:, -52:]
    if not np.all(latest[:, -1] == 1) or not np.isfinite(latest).all():
        raise ValueError('invalid calibration frames')
    mean, std = latest.mean(0), latest.std(0)
    discrete = np.r_[13:17, 25:29, 48:52]
    mean[discrete], std[discrete] = 0., 1.
    # Calibrating on neutral control gives constant multipliers and often flat contacts.
    floors = np.r_[np.full(13, .01), np.full(16, .1), np.full(12, .05),
                   np.full(4, 5.), np.full(3, .05), np.ones(4)]
    return np.tile(mean, 3), np.tile(np.maximum(std, floors), 3)


class Network(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.register_buffer('center', torch.zeros(156))
        self.register_buffer('scale', torch.ones(156))
        self.layers = nn.Sequential(nn.Linear(156, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, outputs))
        if outputs == 3:
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(((x-self.center)/self.scale).clamp(-10., 10.))


def read_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['version'] != VERSION or state['hyper'] != HYPER:
        raise ValueError('incompatible observation, action, reward or training schema')
    for group in ('actor', 'critic'):
        if not all(torch.isfinite(v).all() for v in state[group].values()):
            raise ValueError('nonfinite model parameters')
        if not (state[group]['scale'] > 0).all():
            raise ValueError('invalid normalizer')
    return state


def load_policy(path):
    with torch.random.fork_rng(devices=[]):
        actor = Network(3)
    actor.load_state_dict(read_checkpoint(path)['actor'])
    actor.eval()

    @torch.inference_mode()
    def infer(obs):
        return actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
    return infer


def gae(rewards, values):
    """One complete episode, no bootstrapping beyond its terminal transition."""
    delta = rewards - values
    delta[:-1] += HYPER['gamma'] * values[1:]
    for i in range(len(delta)-2, -1, -1):
        delta[i] += HYPER['gamma']*HYPER['gae_lambda']*delta[i+1]
    return delta


class PPO:
    def __init__(self, device='cpu'):
        self.device = device
        self.actor, self.critic = Network(3), Network(1)
        # Never migrate a module after constructing its optimizer. Device transfers
        # can replace Parameter objects and silently leave stale Adam references.
        self.fit_actor = self.actor if device == 'cpu' else copy.deepcopy(self.actor).to(device)
        self.fit_critic = self.critic if device == 'cpu' else copy.deepcopy(self.critic).to(device)
        self.params = list(self.fit_actor.parameters()) + list(self.fit_critic.parameters())
        self.optim = torch.optim.Adam(self.params, lr=HYPER['lr'])

    def calibrate(self, obs):
        mean, std = normalization(obs)
        for net in (self.actor, self.critic):
            net.center.copy_(torch.as_tensor(mean))
            net.scale.copy_(torch.as_tensor(std))

    @torch.inference_mode()
    def sample(self, obs):
        return Normal(self.actor(torch.as_tensor(obs, dtype=torch.float32)), HYPER['std']).sample().numpy()

    @torch.no_grad()
    def rollout(self, obs, actions, rewards):
        x, u, r = (torch.as_tensor(arr, dtype=torch.float32) for arr in (obs, actions, rewards))
        old = Normal(self.actor(x), HYPER['std']).log_prob(u).sum(-1)
        v = self.critic(x).squeeze(-1)
        adv = gae(r, v)
        return x, u, old, v, adv, v+adv

    def update(self, episodes):
        # Train a device-local copy so sampling and deployment use identical CPU math.
        x, u, old, _, adv, returns = (torch.cat(chunk).to(self.device) for chunk in zip(*episodes))
        if len(x) < 2:
            raise ValueError('at least two policy steps required')
        adv = (adv-adv.mean()) / (adv.std(unbiased=False)+1.e-8)
        if self.device != 'cpu':
            self.fit_actor.load_state_dict(self.actor.state_dict())
            self.fit_critic.load_state_dict(self.critic.state_dict())
        before = self.fit_actor.layers[-1].weight.detach().clone()
        stats = []
        for _ in range(HYPER['epochs']):
            for idx in torch.randperm(len(x)).split(HYPER['minibatch']):
                lp = Normal(self.fit_actor(x[idx]), HYPER['std']).log_prob(u[idx]).sum(-1)
                change = lp - old[idx]
                ratio = change.exp()
                clipped = ratio.clamp(1-HYPER['clip'], 1+HYPER['clip'])
                policy_loss = -torch.minimum(ratio*adv[idx], clipped*adv[idx]).mean()
                value_loss = (self.fit_critic(x[idx]).squeeze(-1)-returns[idx]).square().mean()
                loss = policy_loss+.5*value_loss
                if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
                    raise FloatingPointError('nonfinite PPO update')
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.params, .5, error_if_nonfinite=True)
                self.optim.step()
                stats.append(torch.stack((policy_loss, value_loss, norm, ratio.mean(),
                                          (ratio-1-change).mean(), (ratio != clipped).float().mean())).detach())
        means = torch.stack(stats).mean(0).tolist()
        delta = (self.fit_actor.layers[-1].weight-before).abs().max().item()
        if self.device != 'cpu':
            self.actor.load_state_dict(self.fit_actor.state_dict())
            self.critic.load_state_dict(self.fit_critic.state_dict())
        if not delta > 0. or not all(torch.isfinite(p).all() for p in self.params):
            raise FloatingPointError('no finite actor update')
        return dict(zip(('policy_loss', 'value_loss', 'grad_norm', 'ratio', 'kl', 'clip_fraction'), means),
                    actor_delta=delta, optimizer_steps=len(stats))

    def save(self, path, metadata):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(version=VERSION, hyper=HYPER, actor=self.actor.state_dict(),
                        critic=self.critic.state_dict(), optimizer=self.optim.state_dict(),
                        rng=torch.get_rng_state(), metadata=metadata), tmp)
        read_checkpoint(tmp)
        os.replace(tmp, path)

    def restore(self, path):
        state = read_checkpoint(path)
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.optim.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        return state['metadata']
