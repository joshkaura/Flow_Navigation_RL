import pytest
from gymnasium.utils.env_checker import check_env

from flownav.env import FAMILIES, N_ACTIONS, FlowNavEnv, make_graph


@pytest.mark.parametrize("family", list(FAMILIES))
def test_graph_invariants(family):
    fam = FAMILIES[family]
    for seed in range(30):
        g = make_graph(fam, seed)
        assert g.trans.shape == (fam.n_nodes, N_ACTIONS)
        assert (g.trans[g.goal] == g.goal).all()
        assert not g.failure[0] and not g.failure[g.goal]
        for i in range(fam.n_nodes - 1):
            assert (g.trans[i] > i).any()
        assert g.safe_distance()[0] >= 0


def test_gymnasium_checker():
    check_env(FlowNavEnv("simple"), skip_render_check=True)


def test_reset_is_reproducible_and_graph_seed_controls_graph():
    env = FlowNavEnv("medium")
    opts = {"graph_seed": 5, "episode_seed": 9}
    o1, _ = env.reset(options=opts)
    t1, p1 = env.graph.trans.copy(), env.popup.copy()
    o2, _ = env.reset(options=opts)
    assert (t1 == env.graph.trans).all() and (p1 == env.popup).all() and (o1 == o2).all()


def test_termination_truncation_and_reward():
    env = FlowNavEnv("simple")
    env.reset(options={"graph_seed": 1, "episode_seed": 1})
    env.graph.trans[:] = 0
    env.graph.failure[:] = False
    env.popup[:] = 0
    for t in range(env.family.max_steps):
        _, r, term, trunc, _ = env.step(0)
        assert not term and r == pytest.approx(-0.01)
        assert trunc == (t == env.family.max_steps - 1)


def test_goal_terminates_and_pays():
    env = FlowNavEnv("simple")
    env.reset(options={"graph_seed": 1, "episode_seed": 1})
    env.popup[:] = 0
    env.graph.trans[0, 2] = env.graph.goal
    _, r, term, trunc, info = env.step(2)
    assert term and not trunc and r == 1.0 and info["is_goal"]


def test_popup_swallows_action_and_never_starts_at_t0():
    env = FlowNavEnv("hard")
    for ep in range(20):
        env.reset(options={"graph_seed": ep, "episode_seed": ep})
        assert env.popup[0] == 0
    env.popup[:] = 1
    env.graph.trans[0, 1] = 1
    obs, _, _, _, info = env.step(1)
    assert info["node"] == 0 and obs[6] == 1.0 and obs[:6].sum() == 0


def test_oracle_phi_only_adds_a_feature():
    a, b = FlowNavEnv("simple"), FlowNavEnv("simple", oracle_phi=True)
    opts = {"graph_seed": 3, "episode_seed": 3}
    oa, _ = a.reset(options=opts)
    ob, _ = b.reset(options=opts)
    assert len(ob) == len(oa) + 1 and (ob[:-1] == oa).all()
