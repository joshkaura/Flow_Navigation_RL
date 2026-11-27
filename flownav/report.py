from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import FAMILIES
from .evaluate import all_families, episode_specs, mean_ci, run_episodes, wilson
from .policies import MemoryHeuristic, OraclePolicy, RandomPolicy
from .train import ALGOS, load_policy

LABELS = {
    "random": "Random",
    "heuristic": "Memory heuristic",
    "ppo_ff": "PPO-FF (mine)",
    "ppo_lstm": "PPO-LSTM (mine)",
    "sb3_ppo": "SB3 PPO",
    "sb3_rppo": "SB3 RecurrentPPO",
    "oracle": "Oracle (reads the graph)",
}
SUBSET = 40


class _Sampler:
    """Wraps a trained agent so that every act() call samples."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, env):
        self.agent.reset(env)

    def act(self, obs, deterministic=False):
        return self.agent.act(obs, False)


def evaluate_all(steps: int, seeds: int, oracle_phi: bool = False) -> dict:
    seed_list = list(range(seeds))
    res = {}
    if not oracle_phi:
        res["random"] = all_families(RandomPolicy, seed_list)
        res["heuristic"] = all_families(MemoryHeuristic, seed_list)
        res["oracle"] = all_families(lambda s: OraclePolicy(), [0])
        sub = episode_specs()[:SUBSET]
        for k, f in (("random", RandomPolicy), ("heuristic", MemoryHeuristic)):
            res[k]["subset"] = [float(run_episodes(f(s), "simple", sub)["success"].mean()) for s in seed_list]
        res["oracle"]["subset"] = [1.0]
    for algo in ALGOS:
        for mode, det in (("greedy", True), ("sampled", False)):
            try:
                res[f"{algo}/{mode}"] = all_families(
                    lambda s, a=algo: load_policy(a, s, steps, oracle_phi),
                    seed_list,
                    oracle_phi=oracle_phi,
                    deterministic=det,
                )
            except FileNotFoundError:
                continue
            sub = episode_specs()[:SUBSET]
            res[f"{algo}/{mode}"]["subset"] = [
                float(
                    run_episodes(load_policy(algo, s, steps, oracle_phi), "simple", sub, oracle_phi, det)[
                        "success"
                    ].mean()
                )
                for s in seed_list
            ]
    return res


def llm_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    k = int(sum(r["success"] for r in recs))
    p, half = wilson(k, len(recs))
    return {
        "n": len(recs),
        "success": p,
        "ci": half,
        "steps": float(np.mean([r["steps"] for r in recs])),
        "latency_s": float(np.mean([r["latency_s"] for r in recs])),
        "prompt_tokens": float(np.mean([r["prompt_tokens"] for r in recs])),
        "output_tokens": float(np.mean([r["output_tokens"] for r in recs])),
        "invalid": int(sum(r["invalid"] for r in recs)),
    }


def _pct(vals):
    m, h = mean_ci(vals)
    return f"{100 * m:.0f} ± {100 * h:.0f}" if h else f"{100 * m:.0f}"


def tables(res: dict) -> str:
    rows = [("random", "random"), ("heuristic", "heuristic")]
    for a in ALGOS:
        rows += [(f"{a}/greedy", f"{LABELS[a]}, greedy"), (f"{a}/sampled", f"{LABELS[a]}, sampled")]
    rows.append(("oracle", "oracle"))
    fams = list(FAMILIES)
    out = [
        "Success rate (%), mean ± 95% CI over seeds, on 200 held-out graphs per family.",
        "",
        "| Method | " + " | ".join(fams) + " | Steps (simple) |",
        "|---|" + "---|" * (len(fams) + 1),
    ]
    for key, label in rows:
        if key not in res:
            continue
        label = LABELS.get(key, label)
        cells = [_pct(res[key][f]["success"]) for f in fams]
        steps = f"{np.mean(res[key]['simple']['steps']):.1f}"
        out.append(f"| {label} | " + " | ".join(cells) + f" | {steps} |")
    return "\n".join(out)


def headline_plot(res: dict, llm: dict | None, path: Path):
    items = [("Random", "random", "#9a9a9a"), ("Memory heuristic", "heuristic", "#5b8def")]
    for a in ALGOS:
        for mode in ("greedy", "sampled"):
            if f"{a}/{mode}" in res:
                items.append((f"{LABELS[a]}\n{mode}", f"{a}/{mode}", "#e08a3c" if "sb3" in a else "#b3548a"))
    if llm:
        items.append((f"LLM agent\n(qwen3.5:4b, n={llm['n']})", "llm", "#3aa17e"))
    items.append(("Oracle", "oracle", "#333333"))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (_, key, colour) in enumerate(items):
        if key == "llm":
            m, h = llm["success"], llm["ci"]
        else:
            m, h = mean_ci(res[key]["simple"]["success"])
        ax.bar(i, 100 * m, color=colour, yerr=100 * h if h else None, capsize=3)
        ax.text(i, 100 * m + 100 * h + 1.5, f"{100 * m:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=8)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Held-out Simple graphs (95% CI over 5 training seeds; LLM: Wilson interval over its episodes)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def families_plot(res: dict, path: Path):
    keys = [
        k
        for k in (
            "random",
            "heuristic",
            "ppo_lstm/sampled",
            "ppo_lstm/greedy",
            "sb3_rppo/sampled",
            "sb3_rppo/greedy",
            "oracle",
        )
        if k in res
    ]
    fams = list(FAMILIES)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in keys:
        ms = [100 * mean_ci(res[k][f]["success"])[0] for f in fams]
        ax.plot(
            fams,
            ms,
            marker="o",
            label=LABELS.get(
                k, k.replace("/", ", ").replace("ppo_lstm", LABELS["ppo_lstm"]).replace("sb3_rppo", LABELS["sb3_rppo"])
            ),
        )
    ax.set_ylabel("success rate (%)")
    ax.set_xlabel("family (trained on simple)")
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
