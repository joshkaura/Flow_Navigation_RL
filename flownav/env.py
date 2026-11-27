from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

N_ACTIONS = 5
N_LOOKS = 6
STEP_PENALTY = -0.01
TEST_SEED_BASE = 1_000_000_000
VAL_SEED_BASE = 2_000_000_000

HIDDEN, SCRAMBLED = 1, 2


@dataclass(frozen=True)
class Family:
    name: str
    n_nodes: int
    popup_p: float
    fail_p: float
    max_steps: int


FAMILIES = {
    f.name: f
    for f in (
        Family("simple", 8, 0.05, 0.08, 40),
        Family("medium", 12, 0.10, 0.10, 60),
        Family("hard", 16, 0.15, 0.12, 80),
        Family("shifted", 20, 0.25, 0.15, 100),
    )
}


@dataclass
class Graph:
    trans: np.ndarray
    look: np.ndarray
    failure: np.ndarray
    goal: int

    @property
    def n_nodes(self) -> int:
        return len(self.look)

    def safe_distance(self) -> np.ndarray:
        n = self.n_nodes
        rev = [set() for _ in range(n)]
        for u in range(n):
            if self.failure[u]:
                continue
            for v in self.trans[u]:
                rev[int(v)].add(u)
        dist = np.full(n, -1, dtype=np.int64)
        dist[self.goal] = 0
        q = deque([self.goal])
        while q:
            v = q.popleft()
            for u in rev[v]:
                if dist[u] < 0:
                    dist[u] = dist[v] + 1
                    q.append(u)
        return dist


def make_graph(family: Family, seed: int) -> Graph:
    rng = np.random.default_rng(seed)
    n, goal = family.n_nodes, family.n_nodes - 1
    while True:
        look = rng.integers(0, N_LOOKS, size=n)
        failure = rng.random(n) < family.fail_p
        failure[0] = failure[goal] = False
        trans = np.zeros((n, N_ACTIONS), dtype=np.int64)
        for i in range(n - 1):
            for a in range(N_ACTIONS):
                u = rng.random()
                if u < 0.20:
                    trans[i, a] = rng.integers(i + 1, min(n, i + 4))
                elif u < 0.45 and i > 0:
                    trans[i, a] = rng.integers(max(0, i - 2), i)
                else:
                    trans[i, a] = i
            if not (trans[i] > i).any():
                trans[i, rng.integers(N_ACTIONS)] = rng.integers(i + 1, min(n, i + 4))
        trans[goal] = goal
        g = Graph(trans, look, failure, goal)
        if g.safe_distance()[0] >= 0:
            return g


class FlowNavEnv(gym.Env):
    """Navigate a graph of app screens from screen 0 to the goal screen.

    Observation (Box, 13 floats, or 14 with oracle_phi):
      0-5   one-hot "look" of the screen shown (looks are shared between screens, so they alias)
      6     1 if a popup hides the screen, else 0
      7-11  one-hot of the action pressed on the previous step (all zero on the first step)
      12    fraction of the step budget used
      13    only with oracle_phi: 1 - d/d_max, d the safe shortest distance to the goal
    Action: Discrete(5), a button slot. What a button does depends on the screen and is never shown.
    Popups: on 5-25% of steps a popup covers the screen for 1-2 steps. The action pressed during a
    popup is swallowed. A popup either hides the screen (look zeroed, flag set) or scrambles it
    (the look of a random other screen is shown).
    Reward: -0.01 per step, +1 on the goal, -1 on a failure screen.
    Terminated on goal or failure screens. Truncated at the family's step budget.
    """

    metadata = {"render_modes": []}

    def __init__(self, family: str | Family = "simple", oracle_phi: bool = False):
        self.family = FAMILIES[family] if isinstance(family, str) else family
        self.oracle_phi = oracle_phi
        self.obs_dim = N_LOOKS + 1 + N_ACTIONS + 1 + int(oracle_phi)
        self.observation_space = spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.graph: Graph | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        graph_seed = options.get("graph_seed")
        if graph_seed is None:
            graph_seed = int(self.np_random.integers(0, TEST_SEED_BASE))
        episode_seed = options.get("episode_seed")
        if episode_seed is None:
            episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.graph = make_graph(self.family, graph_seed)
        self._phi = self._make_phi()
        self._schedule(np.random.default_rng(episode_seed))
        self.node, self.t, self.prev_action = 0, 0, -1
        return self._obs(), self._info()

    def _make_phi(self):
        d = self.graph.safe_distance()
        dmax = max(d.max(), 1)
        return np.where(d < 0, 0.0, 1.0 - d / dmax).astype(np.float32)

    def _schedule(self, rng):
        T, n = self.family.max_steps, self.graph.n_nodes
        self.popup = np.zeros(T + 1, dtype=np.int64)
        self.shown_node = rng.integers(0, n, size=T + 1)
        t = 1
        while t < T:
            if rng.random() < self.family.popup_p:
                kind = HIDDEN if rng.random() < 0.5 else SCRAMBLED
                dur = int(rng.integers(1, 3))
                self.popup[t : t + dur] = kind
                t += dur
            t += 1

    def _obs(self):
        o = np.zeros(self.obs_dim, dtype=np.float32)
        kind = self.popup[self.t]
        if kind == HIDDEN:
            o[N_LOOKS] = 1.0
        else:
            shown = self.node if kind == 0 else int(self.shown_node[self.t])
            o[self.graph.look[shown]] = 1.0
            if self.oracle_phi:
                o[-1] = self._phi[shown]
        if self.prev_action >= 0:
            o[N_LOOKS + 1 + self.prev_action] = 1.0
        o[N_LOOKS + 1 + N_ACTIONS] = self.t / self.family.max_steps
        return o

    def _info(self):
        return {"node": self.node, "popup": int(self.popup[self.t])}

    def step(self, action):
        action = int(action)
        swallowed = self.popup[self.t] != 0
        if not swallowed:
            self.node = int(self.graph.trans[self.node, action])
        self.prev_action = action
        self.t += 1
        reached = self.node == self.graph.goal
        failed = bool(self.graph.failure[self.node])
        terminated = reached or failed
        truncated = (not terminated) and self.t >= self.family.max_steps
        reward = 1.0 if reached else -1.0 if failed else STEP_PENALTY
        info = self._info()
        info.update(is_goal=reached, is_failure=failed)
        return self._obs(), reward, terminated, truncated, info
