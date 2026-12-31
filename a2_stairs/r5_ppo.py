"""CPU PPO with one shared MPC tuning policy and task-specific value estimates."""
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from . import ppo as r4
from .tuning import ACTION_DIM, FRAME, OBS_DIM as BASE_DIM, R5_OBS_DIM as OBS_DIM, TASKS


TASK_BITS = slice(BASE_DIM + 4, BASE_DIM + 4 + len(TASKS))
UP = TASKS.index('up')
VERSION = 'a2-r5-173-shared-5d-five-values-v1'
HYPER = {**r4.HYPER, 'minibatch': 'full', 'task_weight': 'equal', 'value_rms_floor': 1.}


def observations(array):
    x = torch.as_tensor(array, dtype=torch.float32)
    if x.ndim not in (1, 2) or x.shape[-1] != OBS_DIM or not torch.isfinite(x).all():
        raise ValueError('expected finite R5 observations')
    bits = x[..., TASK_BITS]
    if not (((bits == 0) | (bits == 1)).all() and (bits.sum(-1) == 1).all()):
        raise ValueError('expected a one-hot motion task')
    return x


class Features(nn.Module):
    """The two input projections are blocks of the same first affine layer."""
    def __init__(self):
        super().__init__()
        # Fixed physical scales keep short tasks independent of the stair calibration.
        # Velocity, gravity, angular rate, height, orientation, contacts, foot speed,
        # vertical force error (N), active multipliers and status indicators.
        scale = [.25]*3 + [1.]*3 + [.5]*3 + [.05] + [.15]*3 + [1.]*16
        scale += [.5]*12 + [30.]*4 + [1.]*7
        assert len(scale) == FRAME
        self.register_buffer('scale', torch.tensor(scale*3 + [1., 1.]))
        self.register_buffer('context_scale', torch.tensor([.25, .25, .5, .5] + [1.]*11))
        self.register_buffer('up_center', torch.zeros(BASE_DIM))
        self.register_buffer('up_scale', self.scale.clone())
        self.base = nn.Linear(BASE_DIM, 64)
        self.context = nn.Linear(OBS_DIM-BASE_DIM, 64, bias=False)
        self.hidden = nn.Linear(64, 64)

    def forward(self, x):
        base = x[..., :BASE_DIM]
        up = x[..., TASK_BITS][..., UP:UP+1].bool()
        z = torch.where(up, (base-self.up_center)/self.up_scale, base/self.scale)
        extra = x[..., BASE_DIM:]/self.context_scale
        h = self.base(z.clamp(-10., 10.)) + self.context(extra.clamp(-10., 10.))
        return self.hidden(h.tanh()).tanh()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = Features()
        self.mean = nn.Linear(64, ACTION_DIM)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        # Optional fixed projection of the SAME hidden state, not another policy.
        self.register_buffer('up_weight', torch.zeros_like(self.mean.weight))
        self.register_buffer('up_bias', torch.zeros_like(self.mean.bias))

    @torch.no_grad()
    def transfer(self, source):
        self.features.up_center.copy_(source['center'])
        self.features.up_scale.copy_(source['scale'])
        self.features.context.weight.zero_()
        for layer, index in ((self.features.base, 0), (self.features.hidden, 2)):
            layer.weight.copy_(source[f'layers.{index}.weight'])
            layer.bias.copy_(source[f'layers.{index}.bias'])
        self.up_weight.copy_(source['layers.4.weight'])
        self.up_bias.copy_(source['layers.4.bias'])

    def forward(self, x):
        h = self.features(x)
        up = x[..., TASK_BITS][..., UP:UP+1]
        return self.mean(h) + up*F.linear(h, self.up_weight, self.up_bias)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = Features()
        self.heads = nn.Linear(64, len(TASKS))

    def forward(self, x):
        return (self.heads(self.features(x))*x[..., TASK_BITS]).sum(-1)


def task_stats(x, adv, returns):
    """Each represented task contributes exactly one equal share of the loss."""
    bits = x[:, TASK_BITS]
    counts = bits.sum(0)
    weights = (bits / counts.clamp_min(1.)).sum(-1)/(counts > 0).sum()
    normalized = torch.empty_like(adv)
    scale = torch.full_like(counts, HYPER['value_rms_floor'])
    for index, mask in enumerate(bits.T.bool()):
        if not mask.any():
            continue
        # Stable even for a single step or a constant advantage within a task.
        std, mean = torch.std_mean(adv[mask], unbiased=False)
        normalized[mask] = (adv[mask]-mean) / std.clamp_min(1.e-8)
        scale[index] = returns[mask].square().mean().sqrt().clamp_min(HYPER['value_rms_floor'])
    return weights, normalized, scale, counts


class PPO:
    def __init__(self, init_r4=None):
        self.actor, self.critic = Actor(), Critic()
        if init_r4 is not None:
            self.actor.transfer(r4.read_checkpoint(init_r4)['actor'])
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optim = torch.optim.Adam(self.params, lr=HYPER['lr'])

    @torch.inference_mode()
    def sample(self, obs):
        return Normal(self.actor(observations(obs)), HYPER['std']).sample().numpy()

    @torch.no_grad()
    def rollout(self, obs, actions, rewards):
        x = observations(obs)
        u = torch.as_tensor(actions, dtype=torch.float32)
        r = torch.as_tensor(rewards, dtype=torch.float32)
        if (x.ndim != 2 or len(x) == 0 or u.shape != (len(x), ACTION_DIM)
                or r.shape != (len(x),) or not torch.isfinite(u).all() or not torch.isfinite(r).all()):
            raise ValueError('invalid R5 episode')
        old = Normal(self.actor(x), HYPER['std']).log_prob(u).sum(-1)
        v = self.critic(x)
        adv = r4.gae(r, v)
        return x, u, old, v, adv, v + adv

    def update(self, episodes):
        x, u, old, _, adv, returns = map(torch.cat, zip(*episodes))
        if len(x) < 2:
            raise ValueError('at least two policy steps required')
        weights, adv, scales, counts = task_stats(x, adv, returns)
        # Keep the critic and GAE in physical return units. Only scale the loss.
        scale = x[:, TASK_BITS] @ scales
        before = self.actor.mean.weight.detach().clone()
        stats = []
        for _ in range(HYPER['epochs']):
            mean = self.actor(x)
            mean.retain_grad()
            logp = Normal(mean, HYPER['std']).log_prob(u).sum(-1)
            change = logp-old
            ratio = change.exp()
            clipped = ratio.clamp(1-HYPER['clip'], 1+HYPER['clip'])
            policy = -weights @ torch.minimum(ratio*adv, clipped*adv)
            value = weights @ ((self.critic(x)-returns)/scale).square()
            loss = policy + .5*value
            if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
                raise FloatingPointError('nonfinite R5 PPO loss')
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.params, .5, error_if_nonfinite=True)
            self.optim.step()
            with torch.no_grad():
                stats.append(torch.cat([torch.stack([
                    policy, value, norm, weights @ ratio, weights @ (ratio-1-change),
                    weights @ (ratio != clipped).float()]), mean.grad.square().mean(0)]))
        if not all(torch.isfinite(p).all() for p in self.params):
            raise FloatingPointError('nonfinite R5 model parameters')
        result = torch.stack(stats).mean(0)
        delta = (self.actor.mean.weight.detach()-before).abs().max().item()
        return dict(zip(('policy_loss', 'value_loss', 'grad_norm', 'ratio', 'kl', 'clip_fraction'),
                        result[:6].tolist()),
                    optimizer_steps=len(stats), actor_delta=delta,
                    task_steps=dict(zip(TASKS, counts.long().tolist())),
                    value_scales=dict(zip(TASKS, scales.tolist())),
                    actor_grad_rms=result[6:].sqrt().tolist())

    def save(self, path, metadata):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(version=VERSION, tasks=TASKS, hyper=HYPER, actor=self.actor.state_dict(),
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


def read_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['version'] != VERSION or state['hyper'] != HYPER or state['tasks'] != TASKS:
        raise ValueError('incompatible R5 checkpoint')
    for name in ('actor', 'critic'):
        for key, value in state[name].items():
            if not torch.isfinite(value).all() or (key.endswith('scale') and (value <= 0).any()):
                raise ValueError(f'invalid {name} parameter {key}')
    return state


def load_policy(path, *, sample=False):
    """Create a worker-local policy. Only training draws exploration noise."""
    with torch.random.fork_rng(devices=[]):
        actor = Actor()
    actor.load_state_dict(read_checkpoint(path)['actor'])
    actor.eval()

    # Time the same stages in training and evaluation without touching the RNG.
    stages = {}

    @torch.inference_mode()
    def infer(obs):
        stages.clear()
        start = time.perf_counter()
        x = observations(obs)
        ready = time.perf_counter()
        stages['input_s'] = ready - start
        mean = actor(x)
        predicted = time.perf_counter()
        stages['forward_s'] = predicted - ready
        if sample:
            action = Normal(mean, HYPER['std']).sample()
            stages['sample_s'] = time.perf_counter() - predicted
        else:
            action = mean
            stages['sample_s'] = 0.
        return action.numpy()

    infer.stages = stages
    return infer
