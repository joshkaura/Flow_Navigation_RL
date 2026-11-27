from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Net(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, recurrent: bool, hidden: int = 128):
        super().__init__()
        self.recurrent, self.hidden = recurrent, hidden
        self.emb = nn.Linear(obs_dim, hidden)
        if recurrent:
            self.rnn = nn.LSTM(hidden, hidden, batch_first=True)
        else:
            self.fc = nn.Linear(hidden, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        z = F.relu(self.emb(x))
        if self.recurrent:
            z, state = self.rnn(z, state)
        else:
            z = F.relu(self.fc(z))
        return self.pi(z), self.v(z).squeeze(-1), state


class PPO:
    """Clipped-objective PPO over whole episodes. The recurrent variant is an LSTM that starts every
    episode from a zero state. Truncated episodes bootstrap from the value of their last observation."""

    def __init__(
        self,
        obs_dim,
        n_actions,
        recurrent=False,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        clip=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        epochs=4,
        minibatch_episodes=16,
        seed=0,
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.net = Net(obs_dim, n_actions, recurrent)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.recurrent, self.gamma, self.lam, self.clip = recurrent, gamma, lam, clip
        self.ent_coef, self.vf_coef, self.epochs, self.mb = ent_coef, vf_coef, epochs, minibatch_episodes
        self.state = None

    def reset(self, env=None):
        self.state = None

    @torch.no_grad()
    def act(self, obs, deterministic=False, with_extras=False):
        x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        logits, value, self.state = self.net(x, self.state)
        logits = logits[0, 0]
        if deterministic:
            a = int(logits.argmax())
        else:
            a = int(torch.multinomial(F.softmax(logits, -1), 1, generator=self.gen))
        if with_extras:
            return a, float(F.log_softmax(logits, -1)[a]), float(value[0, 0])
        return a

    @torch.no_grad()
    def value(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
        return float(self.net(x, self.state)[1][0, 0])

    def collect_episode(self, env):
        obs, _ = env.reset()
        self.reset()
        ep = {"obs": [], "act": [], "logp": [], "val": [], "rew": []}
        terminated = truncated = False
        while not (terminated or truncated):
            a, lp, v = self.act(obs, with_extras=True)
            ep["obs"].append(obs)
            ep["act"].append(a)
            ep["logp"].append(lp)
            ep["val"].append(v)
            obs, r, terminated, truncated, _ = env.step(a)
            ep["rew"].append(r)
        ep["last_val"] = 0.0 if terminated else self.value(obs)
        ep["success"] = float(terminated and ep["rew"][-1] > 0)
        return ep

    def _gae(self, ep):
        val = np.asarray(ep["val"] + [ep["last_val"]], dtype=np.float32)
        rew = np.asarray(ep["rew"], dtype=np.float32)
        adv = np.zeros(len(rew), dtype=np.float32)
        g = 0.0
        for t in reversed(range(len(rew))):
            delta = rew[t] + self.gamma * val[t + 1] - val[t]
            g = delta + self.gamma * self.lam * g
            adv[t] = g
        return adv, adv + val[:-1]

    def update(self, episodes):
        for ep in episodes:
            ep["adv"], ep["ret"] = self._gae(ep)
        all_adv = np.concatenate([e["adv"] for e in episodes])
        mean, std = all_adv.mean(), all_adv.std() + 1e-8
        for _ in range(self.epochs):
            order = self.rng.permutation(len(episodes))
            for i in range(0, len(order), self.mb):
                self._step([episodes[j] for j in order[i : i + self.mb]], mean, std)

    def _step(self, eps, mean, std):
        B, T = len(eps), max(len(e["act"]) for e in eps)
        D = len(eps[0]["obs"][0])
        obs, act = torch.zeros(B, T, D), torch.zeros(B, T, dtype=torch.long)
        logp, adv, ret, mask = (torch.zeros(B, T) for _ in range(4))
        for b, e in enumerate(eps):
            n = len(e["act"])
            obs[b, :n] = torch.as_tensor(np.asarray(e["obs"]))
            act[b, :n] = torch.as_tensor(e["act"])
            logp[b, :n] = torch.as_tensor(e["logp"], dtype=torch.float32)
            adv[b, :n] = torch.as_tensor((e["adv"] - mean) / std)
            ret[b, :n] = torch.as_tensor(e["ret"])
            mask[b, :n] = 1.0
        logits, v, _ = self.net(obs)
        dist = torch.distributions.Categorical(logits=logits)
        ratio = torch.exp(dist.log_prob(act) - logp)
        surr = torch.min(ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv)
        n = mask.sum()
        pi_loss = -(surr * mask).sum() / n
        v_loss = (((v - ret) ** 2) * mask).sum() / n
        ent = (dist.entropy() * mask).sum() / n
        loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        self.opt.step()


def train_ppo(env, total_steps: int, recurrent: bool, seed: int, episodes_per_update: int = 32, **kw) -> PPO:
    env.reset(seed=seed)
    agent = PPO(env.obs_dim, env.action_space.n, recurrent=recurrent, seed=seed, **kw)
    steps = 0
    while steps < total_steps:
        eps = [agent.collect_episode(env) for _ in range(episodes_per_update)]
        steps += sum(len(e["act"]) for e in eps)
        agent.update(eps)
    return agent
