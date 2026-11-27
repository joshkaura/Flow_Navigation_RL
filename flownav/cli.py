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

    r = sub.add_parser("report", help="rebuild tables and figures from the saved results (seconds, no training)")
    r.add_argument("--steps", type=int, default=DEFAULT_STEPS)

    g = sub.add_parser("llm", help="run the Ollama LLM agent on the first N held-out graphs of a family")
    g.add_argument("--model", default="qwen3.5:4b")
    g.add_argument("--family", default="simple")
    g.add_argument("--n", type=int, default=40)
    g.add_argument("--hint", action="store_true", help="add a one-line exploration strategy to the prompt")

    sub.add_parser("tabular", help="tabular Q-learning on one fixed graph")

    a = p.parse_args(argv)
    if a.cmd == "train":
        from .policies import ALGOS
        from .train import train_all

        train_all(a.algos or ALGOS, range(a.seeds), a.steps, a.oracle_phi, a.jobs)
    elif a.cmd == "evaluate":
        _evaluate(a.steps, a.seeds)
    elif a.cmd == "report":
        _report(a.steps)
    elif a.cmd == "llm":
        from .llm import evaluate_llm

        tag = a.model.replace(":", "-")
        suffix = "_hint" if a.hint else ""
        evaluate_llm(a.model, a.family, a.n, RESULTS / "llm" / f"{tag}_{a.family}{suffix}.jsonl", a.hint)
    elif a.cmd == "tabular":
        _tabular()


def _tag(steps: int) -> str:
    return f"{steps // 1_000_000}M"


def _evaluate(steps: int, seeds: int):
    from .report import build, evaluate_all

    RESULTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    res = evaluate_all(steps, seeds)
    (RESULTS / f"results_{_tag(steps)}.json").write_text(json.dumps(res))
    phi = evaluate_all(steps, seeds, oracle_phi=True)
    if phi:
        (RESULTS / f"results_oracle_phi_{_tag(steps)}.json").write_text(json.dumps(phi))
    print(build(res, RESULTS, ASSETS, _tag(steps)))


def _report(steps: int):
    from .report import build

    ASSETS.mkdir(exist_ok=True)
    res = json.loads((RESULTS / f"results_{_tag(steps)}.json").read_text())
    print(build(res, RESULTS, ASSETS, _tag(steps)))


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
