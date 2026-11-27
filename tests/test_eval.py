import numpy as np

from flownav.env import FlowNavEnv
from flownav.evaluate import episode_specs, mean_ci, run_episodes, wilson
from flownav.llm import render
from flownav.policies import MemoryHeuristic, OraclePolicy, RandomPolicy


def test_evaluation_is_deterministic():
    specs = episode_specs(20)
    a = run_episodes(RandomPolicy(3), "medium", specs)
    b = run_episodes(RandomPolicy(3), "medium", specs)
    assert (a["steps"] == b["steps"]).all() and (a["success"] == b["success"]).all()


def test_every_method_sees_the_same_graphs_and_popups():
    specs = episode_specs(5)
    seen = []
    for policy in (RandomPolicy(0), MemoryHeuristic(0), OraclePolicy()):
        env = FlowNavEnv("hard")
        run = []
        for gs, es in specs:
            env.reset(options={"graph_seed": gs, "episode_seed": es})
            policy.reset(env)
            run.append((env.graph.trans.tobytes(), env.popup.tobytes()))
        seen.append(run)
    assert seen[0] == seen[1] == seen[2]


def test_oracle_always_reaches_goal():
    for fam in ("simple", "shifted"):
        assert run_episodes(OraclePolicy(), fam, episode_specs(30))["success"].all()


def test_heuristic_beats_random_on_simple():
    specs = episode_specs(150)
    h = np.mean([run_episodes(MemoryHeuristic(s), "simple", specs)["success"].mean() for s in range(3)])
    r = np.mean([run_episodes(RandomPolicy(s), "simple", specs)["success"].mean() for s in range(3)])
    assert h > r


def test_ci_helpers():
    m, h = mean_ci([0.5, 0.5, 0.5])
    assert m == 0.5 and h == 0.0
    p, half = wilson(50, 100)
    assert p == 0.5 and 0.09 < half < 0.11


def test_llm_render():
    env = FlowNavEnv("simple")
    obs, _ = env.reset(options={"graph_seed": 1, "episode_seed": 1})
    assert "Step 1 of 40" in render(obs, 40) and "none" in render(obs, 40)
    env.popup[1] = 1
    obs, *_ = env.step(3)
    text = render(obs, 40)
    assert "popup" in text and "button 3" in text
