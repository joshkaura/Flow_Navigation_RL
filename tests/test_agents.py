import numpy as np
import torch

from flownav.env import FlowNavEnv
from flownav.ppo import PPO
from flownav.tabular import TabularQ, train_tabular


def test_tabular_update_touches_only_the_acted_state():
    q = TabularQ(4)
    q.update(s=1, a=2, r=1.0, s2=3, terminated=True)
    assert q.Q[1, 2] > 0 and np.count_nonzero(q.Q) == 1
    q.update(s=0, a=0, r=0.0, s2=1, terminated=False)
    assert q.Q[0, 0] > 0 and q.Q[3].sum() == 0


def test_tabular_solves_a_fixed_graph():
    _, curve = train_tabular(graph_seed=7, episodes=400)
    assert np.mean(curve[-100:]) > 0.9


def test_ppo_stored_logprobs_match_recomputed_ones():
    for recurrent in (False, True):
        agent = PPO(13, 5, recurrent=recurrent, seed=0)
        ep = agent.collect_episode(FlowNavEnv("simple"))
        obs = torch.as_tensor(np.asarray(ep["obs"]), dtype=torch.float32)[None]
        logits, values, _ = agent.net(obs)
        logp = torch.log_softmax(logits[0], -1)[range(len(ep["act"])), ep["act"]]
        assert np.allclose(logp.detach().numpy(), ep["logp"], atol=1e-5)
        assert np.allclose(values[0].detach().numpy(), ep["val"], atol=1e-5)


def test_gae_bootstraps_truncated_but_not_terminated_episodes():
    agent = PPO(13, 5, seed=0, gamma=1.0, lam=1.0)
    ep = {"val": [0.0, 0.0], "rew": [0.0, 1.0], "last_val": 5.0}
    adv, _ = agent._gae(ep)
    assert adv[-1] == 6.0
    ep["last_val"] = 0.0
    assert agent._gae(ep)[0][-1] == 1.0


def test_same_seed_gives_same_policy():
    from flownav.ppo import train_ppo

    a = train_ppo(FlowNavEnv("simple"), 3000, True, seed=4, episodes_per_update=8)
    b = train_ppo(FlowNavEnv("simple"), 3000, True, seed=4, episodes_per_update=8)
    for p, q in zip(a.net.parameters(), b.net.parameters(), strict=True):
        assert torch.equal(p, q)
