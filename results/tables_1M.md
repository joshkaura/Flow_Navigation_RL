Success rate (%), mean ± 95% CI over seeds, on 200 held-out graphs per family.

| Method | simple | medium | hard | shifted | Steps (simple) |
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

First 40 held-out Simple graphs. RL rows: mean ± 95% CI over 5 training seeds. LLM rows: one run, Wilson interval.

| Agent | Success (%) | Episodes | Steps per episode | Seconds per episode |
|---|---|---|---|---|
| Random | 64 ± 7 | 40 per seed | | |
| Memory heuristic | 67 ± 13 | 40 per seed | | |
| PPO-LSTM (mine), sampled | 63 ± 13 | 40 per seed | | |
| PPO-LSTM (mine), greedy | 46 ± 17 | 40 per seed | | |
| SB3 RecurrentPPO, sampled | 59 ± 5 | 40 per seed | | |
| SB3 RecurrentPPO, greedy | 52 ± 16 | 40 per seed | | |
| LLM agent | 41 ± 15 | 40 | 21.8 | 75 |
| LLM agent + strategy hint | 46 ± 19 | 22 | 21.2 | 72 |
| Oracle | 100 | 40 | | |
