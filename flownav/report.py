from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import FAMILIES
from .evaluate import all_families, episode_specs, mean_ci, run_episodes, wilson
from .policies import ALGOS, MemoryHeuristic, OraclePolicy, RandomPolicy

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
SHORT = {"ppo_ff": "PPO-FF", "ppo_lstm": "PPO-LSTM", "sb3_ppo": "SB3 PPO", "sb3_rppo": "SB3 RPPO"}


class _Sampler:
    """Wraps a trained agent so that every act() call samples."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, env):
        self.agent.reset(env)

    def act(self, obs, deterministic=False):
        return self.agent.act(obs, False)


def _subset(factory, seeds, oracle_phi=False, deterministic=True):
    return [
        float(run_episodes(factory(s), "simple", episode_specs()[:SUBSET], oracle_phi, deterministic)["success"].mean())
        for s in seeds
    ]


def evaluate_all(steps: int, seeds: int, oracle_phi: bool = False) -> dict:
    from .train import load_policy

    seed_list = list(range(seeds))
    res = {}
    if not oracle_phi:
        for key, factory, ss in (
            ("random", RandomPolicy, seed_list),
            ("heuristic", MemoryHeuristic, seed_list),
            ("oracle", lambda s: OraclePolicy(), [0]),
        ):
            res[key] = all_families(factory, ss)
            res[key]["subset"] = _subset(factory, ss)
    for algo in ALGOS:
        for mode, det in (("greedy", True), ("sampled", False)):
            try:
                factory = lambda s, a=algo: load_policy(a, s, steps, oracle_phi)  # noqa: E731
                res[f"{algo}/{mode}"] = all_families(factory, seed_list, oracle_phi=oracle_phi, deterministic=det)
            except FileNotFoundError:
                continue
            res[f"{algo}/{mode}"]["subset"] = _subset(factory, seed_list, oracle_phi, det)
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


LLM_RUNS = (
    ("LLM agent", "qwen3.5-4b_simple.jsonl"),
    ("LLM agent + strategy hint", "qwen3.5-4b_simple_hint.jsonl"),
)


def build(res: dict, results_dir: Path, assets_dir: Path, tag: str) -> str:
    llms = {}
    for name, fname in LLM_RUNS:
        s = llm_summary(results_dir / "llm" / fname)
        if s:
            llms[name] = s
    (results_dir / "llm_summary.json").write_text(json.dumps(llms, indent=1))
    text = tables(res) + "\n\n" + llm_table(res, llms) + "\n"
    (results_dir / f"tables_{tag}.md").write_text(text)
    headline_plot(res, llms, assets_dir / "headline.png")
    families_plot(res, assets_dir / "families.png")
    return text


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


def llm_table(res: dict, llms: dict) -> str:
    keys = ["random", "heuristic", "ppo_lstm/sampled", "ppo_lstm/greedy", "sb3_rppo/sampled", "sb3_rppo/greedy"]
    out = [
        f"First {SUBSET} held-out Simple graphs. RL rows: mean ± 95% CI over 5 training seeds. "
        "LLM rows: one run, Wilson interval.",
        "",
        "| Agent | Success (%) | Episodes | Steps per episode | Seconds per episode |",
        "|---|---|---|---|---|",
    ]
    for k in keys:
        if k not in res:
            continue
        label = LABELS.get(k, k)
        if "/" in k:
            algo, mode = k.split("/")
            label = f"{LABELS[algo]}, {mode}"
        out.append(f"| {label} | {_pct(res[k]['subset'])} | {SUBSET} per seed | | |")
    for name, v in llms.items():
        succ = f"{100 * v['success']:.0f} ± {100 * v['ci']:.0f}"
        out.append(f"| {name} | {succ} | {v['n']} | {v['steps']:.1f} | {v['latency_s']:.0f} |")
    out.append(f"| Oracle | 100 | {SUBSET} | | |")
    return "\n".join(out)


def headline_plot(res: dict, llms: dict, path: Path):
    items = [("Random", "random", "#9a9a9a"), ("Memory\nheuristic", "heuristic", "#5b8def")]
    for a in ALGOS:
        for mode in ("greedy", "sampled"):
            if f"{a}/{mode}" in res:
                items.append((f"{SHORT[a]}\n{mode}", f"{a}/{mode}", "#e08a3c" if "sb3" in a else "#b3548a"))
    for name, v in llms.items():
        short = name.replace("LLM agent", "LLM 4B").replace(" + strategy hint", " + hint")
        items.append((f"{short}\nn={v['n']}", v, "#3aa17e"))
    items.append(("Oracle", "oracle", "#333333"))
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for i, (_, key, colour) in enumerate(items):
        if isinstance(key, dict):
            m, h = key["success"], key["ci"]
        else:
            m, h = mean_ci(res[key]["simple"]["success"])
        ax.bar(i, 100 * m, color=colour, yerr=100 * h if h else None, capsize=3)
        ax.text(i, 100 * m + 100 * h + 1.5, f"{100 * m:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=8)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Held-out Simple graphs: 95% CI over 5 training seeds (LLM bars: first 40 graphs, Wilson interval)")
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
