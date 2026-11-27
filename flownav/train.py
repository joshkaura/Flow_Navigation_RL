from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .env import FlowNavEnv
from .ppo import train_ppo

ALGOS = ["ppo_ff", "ppo_lstm", "sb3_ppo", "sb3_rppo"]
RUNS = Path("runs")


class SB3Policy:
    def __init__(self, model, recurrent: bool):
        self.model, self.recurrent = model, recurrent

    def reset(self, env=None):
        self.state, self.start = None, np.ones((1,), dtype=bool)

    def act(self, obs, deterministic=False):
        if self.recurrent:
            a, self.state = self.model.predict(
                obs, state=self.state, episode_start=self.start, deterministic=deterministic
            )
            self.start = np.zeros((1,), dtype=bool)
        else:
            a, _ = self.model.predict(obs, deterministic=deterministic)
        return int(a)


def run_dir(algo: str, seed: int, oracle_phi: bool, steps: int) -> Path:
    tag = f"{algo}{'_phi' if oracle_phi else ''}_s{seed}_{steps}"
    return RUNS / tag


def train_one(algo: str, seed: int, steps: int, oracle_phi: bool = False, family: str = "simple") -> Path:
    torch.set_num_threads(1)
    out = run_dir(algo, seed, oracle_phi, steps)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if algo in ("ppo_ff", "ppo_lstm"):
        agent = train_ppo(FlowNavEnv(family, oracle_phi), steps, recurrent=algo == "ppo_lstm", seed=seed)
        torch.save(agent.net.state_dict(), out / "net.pt")
    else:
        from sb3_contrib import RecurrentPPO
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env

        venv = make_vec_env(lambda: FlowNavEnv(family, oracle_phi), n_envs=8, seed=seed)
        kw = dict(n_steps=128, batch_size=256, n_epochs=4, ent_coef=0.01, seed=seed, device="cpu", verbose=0)
        if algo == "sb3_ppo":
            model = PPO("MlpPolicy", venv, **kw)
        else:
            model = RecurrentPPO("MlpLstmPolicy", venv, policy_kwargs={"lstm_hidden_size": 128}, **kw)
        model.learn(steps)
        model.save(out / "model")
    (out / "meta.json").write_text(
        json.dumps({"algo": algo, "seed": seed, "steps": steps, "oracle_phi": oracle_phi, "train_s": time.time() - t0})
    )
    return out


def load_policy(algo: str, seed: int, steps: int, oracle_phi: bool = False):
    out = run_dir(algo, seed, oracle_phi, steps)
    if algo in ("ppo_ff", "ppo_lstm"):
        from .ppo import PPO

        env = FlowNavEnv("simple", oracle_phi)
        agent = PPO(env.obs_dim, env.action_space.n, recurrent=algo == "ppo_lstm", seed=seed)
        agent.net.load_state_dict(torch.load(out / "net.pt"))
        return agent
    if algo == "sb3_ppo":
        from stable_baselines3 import PPO

        return SB3Policy(PPO.load(out / "model", device="cpu"), False)
    from sb3_contrib import RecurrentPPO

    return SB3Policy(RecurrentPPO.load(out / "model", device="cpu"), True)


def _job(args):
    return str(train_one(*args))


def train_all(algos, seeds, steps, oracle_phi=False, jobs=4):
    from multiprocessing import get_context

    todo = [
        (a, s, steps, oracle_phi)
        for a in algos
        for s in seeds
        if not (run_dir(a, s, oracle_phi, steps) / "meta.json").exists()
    ]
    os.environ["OMP_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(jobs) as pool:
        for done in pool.imap_unordered(_job, todo):
            print("trained", done, flush=True)
