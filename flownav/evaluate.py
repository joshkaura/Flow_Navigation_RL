from __future__ import annotations

import time

import numpy as np
from scipy import stats

from .env import FAMILIES, TEST_SEED_BASE, VAL_SEED_BASE, FlowNavEnv

N_TEST = 200


def episode_specs(n: int = N_TEST, base: int = TEST_SEED_BASE) -> list[tuple[int, int]]:
    return [(base + i, base + 7919 * (i + 1)) for i in range(n)]


def val_specs(n: int = 100) -> list[tuple[int, int]]:
    return episode_specs(n, VAL_SEED_BASE)


def run_episodes(policy, family: str, specs, oracle_phi: bool = False, deterministic: bool = True) -> dict:
    env = FlowNavEnv(family, oracle_phi=oracle_phi)
    out = {k: [] for k in ("success", "failure", "steps", "reward", "latency_s")}
    for graph_seed, episode_seed in specs:
        obs, info = env.reset(options={"graph_seed": graph_seed, "episode_seed": episode_seed})
        policy.reset(env)
        done, total, t0 = False, 0.0, time.perf_counter()
        while not done:
            obs, r, terminated, truncated, info = env.step(policy.act(obs, deterministic))
            total += r
            done = terminated or truncated
        out["latency_s"].append(time.perf_counter() - t0)
        out["success"].append(float(info["is_goal"]))
        out["failure"].append(float(info["is_failure"]))
        out["steps"].append(env.t)
        out["reward"].append(total)
    return {k: np.asarray(v) for k, v in out.items()}


def mean_ci(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre), float(half)


def all_families(policy_factory, seeds, specs=None, oracle_phi=False, deterministic=True) -> dict:
    specs = specs or episode_specs()
    res = {}
    for fam in FAMILIES:
        per_seed = [run_episodes(policy_factory(s), fam, specs, oracle_phi, deterministic) for s in seeds]
        res[fam] = {
            "success": [float(r["success"].mean()) for r in per_seed],
            "steps": [float(r["steps"].mean()) for r in per_seed],
            "reward": [float(r["reward"].mean()) for r in per_seed],
        }
    return res
