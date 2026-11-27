from __future__ import annotations

from collections import defaultdict

import numpy as np

from .env import N_ACTIONS, N_LOOKS

ALGOS = ["ppo_ff", "ppo_lstm", "sb3_ppo", "sb3_rppo"]


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env):
        pass

    def act(self, obs, deterministic=False):
        return int(self.rng.integers(N_ACTIONS))


class OraclePolicy:
    """Reads the true node and the true graph, and follows a shortest path that avoids failure screens."""

    name = "oracle"

    def reset(self, env):
        self.env = env.unwrapped
        self.dist = self.env.graph.safe_distance()

    def act(self, obs, deterministic=False):
        g, node = self.env.graph, self.env.node
        best, best_d = 0, 10**9
        for a in range(N_ACTIONS):
            nxt = int(g.trans[node, a])
            d = self.dist[nxt]
            if d >= 0 and not g.failure[nxt] and d < best_d:
                best, best_d = a, d
        return best


class MemoryHeuristic:
    """Observation-only: at each look, press the button pressed least often so far in this episode."""

    name = "memory heuristic"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env):
        self.counts = defaultdict(lambda: np.zeros(N_ACTIONS))

    def act(self, obs, deterministic=False):
        if obs[N_LOOKS] > 0:
            return int(self.rng.integers(N_ACTIONS))
        c = self.counts[int(np.argmax(obs[:N_LOOKS]))]
        a = int(self.rng.choice(np.flatnonzero(c == c.min())))
        c[a] += 1
        return a
