from __future__ import annotations

import numpy as np

from .env import N_ACTIONS, FlowNavEnv


class TabularQ:
    """One-step Q-learning on the true node id, so it only makes sense on one fixed graph."""

    def __init__(self, n_states, n_actions=N_ACTIONS, lr=0.2, gamma=0.99, seed=0):
        self.Q = np.zeros((n_states, n_actions))
        self.lr, self.gamma = lr, gamma
        self.rng = np.random.default_rng(seed)

    def act(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.Q.shape[1]))
        best = np.flatnonzero(self.Q[s] == self.Q[s].max())
        return int(self.rng.choice(best))

    def update(self, s, a, r, s2, terminated):
        target = r if terminated else r + self.gamma * self.Q[s2].max()
        self.Q[s, a] += self.lr * (target - self.Q[s, a])


def train_tabular(family="simple", graph_seed=7, episodes=500, seed=0, eps_decay=0.99):
    env = FlowNavEnv(family)
    agent = TabularQ(env.family.n_nodes, seed=seed)
    eps, curve = 1.0, []
    for ep in range(episodes):
        obs, info = env.reset(options={"graph_seed": graph_seed, "episode_seed": seed * 100003 + ep})
        done = False
        while not done:
            s = info["node"]
            a = agent.act(s, eps)
            obs, r, terminated, truncated, info = env.step(a)
            agent.update(s, a, r, info["node"], terminated)
            done = terminated or truncated
        curve.append(float(info["is_goal"]))
        eps = max(0.05, eps * eps_decay)
    return agent, curve
