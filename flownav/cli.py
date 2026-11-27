from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_STEPS = 1_000_000
RESULTS = Path("results")
ASSETS = Path("assets")


def main(argv=None):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = argparse.ArgumentParser(prog="flownav")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train PPO-FF, PPO-LSTM, SB3 PPO and SB3 RecurrentPPO for several seeds")
    t.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    t.add_argument("--seeds", type=int, default=5)
    t.add_argument("--jobs", type=int, default=4)
    t.add_argument("--algos", nargs="+", default=None)
    t.add_argument("--oracle-phi", action="store_true", help="ablation: add the oracle distance feature")

    e = sub.add_parser("evaluate", help="evaluate everything on the shared held-out graphs and write results/")
    e.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    e.add_argument("--seeds", type=int, default=5)

    g = sub.add_parser("llm", help="run the Ollama LLM agent on the first N held-out graphs of a family")
    g.add_argument("--model", default="qwen3.5:4b")
    g.add_argument("--family", default="simple")
    g.add_argument("--n", type=int, default=40)

    sub.add_parser("tabular", help="tabular Q-learning on one fixed graph")

    a = p.parse_args(argv)
    if a.cmd == "train":
        from .train import ALGOS, train_all

        train_all(a.algos or ALGOS, range(a.seeds), a.steps, a.oracle_phi, a.jobs)
    elif a.cmd == "evaluate":
        _evaluate(a.steps, a.seeds)
    elif a.cmd == "llm":
        from .llm import evaluate_llm

        tag = a.model.replace(":", "-")
        evaluate_llm(a.model, a.family, a.n, RESULTS / "llm" / f"{tag}_{a.family}.jsonl")
    elif a.cmd == "tabular":
        _tabular()


def _evaluate(steps: int, seeds: int):
    from .report import evaluate_all, families_plot, headline_plot, llm_summary, tables

    RESULTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    res = evaluate_all(steps, seeds)
    (RESULTS / "results.json").write_text(json.dumps(res))
    llm = llm_summary(RESULTS / "llm" / "qwen3.5-4b_simple.jsonl")
    if llm:
        (RESULTS / "llm_summary.json").write_text(json.dumps(llm, indent=1))
    phi = evaluate_all(steps, seeds, oracle_phi=True)
    if phi:
        (RESULTS / "results_oracle_phi.json").write_text(json.dumps(phi))
    (RESULTS / "tables.md").write_text(tables(res) + "\n")
    headline_plot(res, llm, ASSETS / "headline.png")
    families_plot(res, ASSETS / "families.png")
    print(tables(res))


def _tabular():
    import numpy as np

    from .tabular import train_tabular

    finals = []
    for seed in range(5):
        _, curve = train_tabular(seed=seed, episodes=500)
        finals.append(float(np.mean(curve[-100:])))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tabular.json").write_text(json.dumps({"last100_success_per_seed": finals}))
    print("tabular last-100 success per seed:", finals)
