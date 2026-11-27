# Flow navigation RL

A toy version of app testing: an agent has to find the goal screen in a randomly generated app where screens look alike and popups sometimes cover the screen. I compare PPO, recurrent PPO, a small local LLM and a short hand-written heuristic on graphs none of them has seen.

![Success rate on held-out Simple graphs for every method](assets/headline.png)

A short heuristic that remembers which buttons it has pressed on each look reaches the goal on 75% of held-out graphs. Random gets 64%. My PPO-FF and PPO-LSTM, and Stable-Baselines3 PPO and RecurrentPPO, get 63-67% when they sample actions and 20-50% when they act greedily, so none of them beats random. A local 4B-parameter LLM agent gets 41% on the 40 graphs it was run on, where random gets 64%. The oracle, which reads the true graph, gets 100%.

## Results

Success rate (%) on 200 held-out graphs per family, mean ± 95% CI over 5 seeds. For the RL agents the seeds are training seeds; for random and the heuristic they are RNG seeds. All agents train on Simple only, so the other families test generalisation. Every method sees the same graphs and popup schedules.

| Method | Simple | Medium | Hard | Shifted | Steps per episode (Simple) |
|---|---|---|---|---|---|
| Random | 64 ± 4 | 48 ± 4 | 31 ± 4 | 18 ± 1 | 21.7 |
| Memory heuristic | 75 ± 2 | 57 ± 4 | 40 ± 4 | 26 ± 3 | 17.2 |
| PPO-FF (mine), greedy | 20 ± 12 | 11 ± 9 | 5 ± 5 | 2 ± 4 | 33.1 |
| PPO-FF (mine), sampled | 63 ± 3 | 46 ± 2 | 34 ± 5 | 18 ± 3 | 21.3 |
| PPO-LSTM (mine), greedy | 39 ± 12 | 24 ± 9 | 13 ± 8 | 9 ± 5 | 26.1 |
| PPO-LSTM (mine), sampled | 65 ± 3 | 48 ± 3 | 32 ± 1 | 19 ± 4 | 21.2 |
| SB3 PPO, greedy | 37 ± 9 | 20 ± 8 | 11 ± 6 | 5 ± 2 | 26.9 |
| SB3 PPO, sampled | 67 ± 5 | 47 ± 4 | 31 ± 2 | 19 ± 3 | 20.7 |
| SB3 RecurrentPPO, greedy | 50 ± 12 | 36 ± 10 | 21 ± 9 | 11 ± 5 | 24.6 |
| SB3 RecurrentPPO, sampled | 64 ± 5 | 45 ± 3 | 30 ± 4 | 18 ± 6 | 21.4 |
| Oracle (reads the graph) | 100 | 100 | 100 | 100 | 3.7 |

The heuristic beats random in every family. Each RL agent was trained for 1M environment steps per seed.

### The local LLM agent

The LLM agent is `qwen3.5:4b` run through Ollama at temperature 0, with the conversation history kept and a JSON-schema reply. It was run on the first 40 Simple graphs only, one run, so compare it with the RL rows on the same 40 graphs:

| Agent (first 40 Simple graphs) | Success (%) |
|---|---|
| Random | 64 ± 7 |
| Memory heuristic | 67 ± 13 |
| PPO-LSTM, sampled / greedy | 63 ± 13 / 46 ± 17 |
| SB3 RecurrentPPO, sampled / greedy | 59 ± 5 / 52 ± 16 |
| LLM agent, 40 episodes | 41 ± 15 (16 of 40) |
| LLM agent with a one-line strategy hint, 22 episodes | 46 ± 19 (10 of 22) |

The LLM intervals are Wilson 95% intervals over episodes, not seeds, so they aren't directly comparable with the RL rows. Of the 40 plain-LLM episodes, 16 reached the goal, 9 hit a trap screen and 15 ran out of steps. An episode took about 75 s on this Mac, which was shared with other jobs. The hint run was stopped early at 22 episodes, so it says little: its interval overlaps the plain run's. The full tables are in `results/tables_1M.md`.

![Success against family difficulty for the main methods](assets/families.png)

## Why random wins

The agent never sees which screen it is on. It sees one of six "looks", and several screens share each look. It also sees whether a popup covers the screen, which button it pressed last, and how much of its step budget is used. What a button does depends on the screen and is never shown, so from one observation there is nothing to say which of the five buttons is best.

What does help is memory: which buttons I already pressed on this look, and what happened. The memory heuristic uses exactly that and nothing else. On each look it presses the button it has pressed least often so far this episode, and it presses at random during popups (`MemoryHeuristic` in `flownav/policies.py`). It is about 15 lines and the best agent here that only sees observations.

The learned agents don't pick that up at this budget. Sampled from, they land on random's level in every family, so what they learned looks like "act randomly". Greedy decoding then makes them worse. My reading, which I haven't tested directly, is that the policy is close to uniform, so the argmax is arbitrary. If that button does nothing, the next observation is almost the same, and the agent presses it again. The step counts fit this: greedy PPO-FF uses 33 of the 40 steps on average, against 21 for random. The recurrent agents do better greedily (SB3 RecurrentPPO 50%, my PPO-LSTM 39%, against 37% and 20% for their feed-forward versions), which is what you'd expect if the hidden state sometimes changes the argmax. Sampled, they are no better than random.

A sanity check that the task itself is learnable: tabular Q-learning, which is given the true screen id, solves one fixed Simple graph, reaching 97-99% success over its last 100 of 500 episodes across 5 seeds (`uv run flownav tabular`). So the difficulty comes from the missing state, not from the rewards.

The LLM agent does worse than random on the 40 graphs it saw. It does keep notes about which buttons it tried, but it often stalls: 15 of its 40 episodes used the whole step budget.

## Run it

```bash
uv sync
uv run flownav report          # rebuilds tables and figures from results/results_1M.json, about a second
uv run pytest -q               # 24 tests, a few seconds, no training
```

To redo the experiments:

```bash
uv run flownav train --steps 1000000 --seeds 5 --jobs 4    # PPO-FF, PPO-LSTM, SB3 PPO, SB3 RecurrentPPO into runs/
uv run flownav evaluate                                    # runs every method on the held-out graphs and rewrites results/ and assets/
uv run flownav tabular                                     # tabular Q-learning on one fixed graph
ollama pull qwen3.5:4b && uv run flownav llm --n 40        # LLM agent on the first 40 Simple graphs
```

Training times are from `runs/*/meta.json`: mean seconds per 1M-step run over 5 seeds, with four runs in parallel on one thread each, on an Apple M-series Mac (12 cores, 32 GB) shared with other jobs. PPO-FF 85 s, PPO-LSTM 193 s, SB3 PPO 65 s, SB3 RecurrentPPO 383 s. I didn't time the full `train` or `evaluate` commands end to end. Model weights (`runs/`) aren't committed, so `report` uses the saved results instead.

## How it works

The environment (`flownav/env.py`) is a Gymnasium env. A graph has 8-20 nodes (screens) and five buttons. Each button on each screen goes forward 1-3 nodes with probability 0.20, back 1-2 nodes with probability 0.25, and otherwise does nothing; every screen except the goal has at least one forward button. The last node is the goal (+1). Some nodes are traps (-1, episode ends). Each step costs -0.01. Popups cover the screen for 1-2 steps on 5-25% of steps, depending on the family, and swallow whatever button is pressed: some hide the screen, others show the look of a different screen.

| Family | Nodes | Popup probability | Trap probability | Step budget |
|---|---|---|---|---|
| Simple | 8 | 0.05 | 0.08 | 40 |
| Medium | 12 | 0.10 | 0.10 | 60 |
| Hard | 16 | 0.15 | 0.12 | 80 |
| Shifted | 20 | 0.25 | 0.15 | 100 |

The test graphs and popup schedules come from fixed seeds (200 per family), so every method plays the same ones. Training graphs come from a different seed range. A graph is only generated if the goal can be reached from the start without passing through a trap, which is why the oracle scores 100%.

The agents:

- PPO-FF and PPO-LSTM (`flownav/ppo.py`) are my own PPO: clipped objective, GAE with gamma 0.99 and lambda 0.95, learning rate 3e-4, entropy coefficient 0.01, 32 whole episodes per update, 4 epochs. The LSTM version has a 128-unit LSTM and trains on whole episodes from a zero state. Episodes cut off by the step limit bootstrap from the value of their last observation.
- SB3 PPO and RecurrentPPO use Stable-Baselines3 and sb3-contrib with defaults except for 8 environments, 128 steps per rollout, batch size 256, 4 epochs and entropy coefficient 0.01. The recurrent one has a 128-unit LSTM. I haven't tuned either.
- The LLM agent (`flownav/llm.py`) gets the look letter, the previous button and the step number as text, and replies with a button and a short note.

Each method is evaluated both ways: greedy (argmax) and sampled from the policy.

## How this evolved

The first version (October 2025) trained PPO-FF and PPO-LSTM on a different graph world and reported no numbers. Its observation included the true distance to the goal, which the agent shouldn't have, and its evaluation was greedy only, with no baseline. In November 2026 I added a random baseline and found that PPO-LSTM reached the goal on 37 ± 6% of unseen graphs and PPO-FF on 16 ± 3%, against 72% for random. Sampled from the same agents, they matched random. I also found bugs: the tabular update used the state after the step (fixing it took tabular from 76% to 100% on its graph), PPO stored the next observation with each action, and torch was never seeded.

This version rebuilds the environment so that the partial observability is real (aliased looks, no distance feature, popups that hide or scramble the screen), fixes those bugs, evaluates every method on fixed held-out graphs both ways, and adds Stable-Baselines3 PPO and RecurrentPPO, a local LLM agent and the memory heuristic. The earlier numbers are from the old environment, so they don't line up with the table above.

## Limitations and next steps

- Every RL agent was trained for 1M steps and nothing else. I also started a 3M-step run, but it was stopped before it finished (SB3 RecurrentPPO had only 3 of 5 seeds), and I haven't evaluated it. So I can't say whether longer training teaches the recurrent agents to use memory.
- The agents got no tuning and no reward shaping. A better setup might change the picture, so the claim is only that these agents, at this budget, don't beat a short heuristic.
- The LLM result is one model, one run, 40 episodes on Simple only. The hint run has 22 episodes. The comparison with RL rows on the same 40 graphs is the fair one, and its interval is wide.
- The graphs are synthetic. The environment is a stand-in for an app, not an app.
- The oracle's 100% comes from the graph generator guaranteeing a safe path.

Next:

1. Finish the 3M-step run and evaluate it, to see whether recurrent agents catch up with the heuristic.
2. Give the recurrent agents an auxiliary memory signal, for example predicting whether the current screen has been visited, and check whether it helps.
3. Run the LLM on all four families with the heuristic's strategy written into the prompt, and with more episodes.

`docs/applying-to-app-testing.md` has a short note on what this does and doesn't say about real app-testing agents.

## Credits

- PPO: Schulman et al., "Proximal Policy Optimization Algorithms" (2017). GAE: Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (2015).
- Stable-Baselines3 and sb3-contrib (MIT), Gymnasium (MIT), PyTorch (BSD-3-Clause), NumPy and SciPy (BSD-3-Clause), Matplotlib (BSD-style).
- LLM agent: Qwen3.5 4B served by Ollama; see the Ollama model page for the model licence.
- Code: MIT, see `LICENSE`.
