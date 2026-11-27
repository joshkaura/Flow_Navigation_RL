# What this says about app-testing agents

This is a toy, so treat the points below as hypotheses to check on a real app, not findings about one.

## What the results suggest

- State tracking mattered more than policy size. A heuristic that only counts which buttons it has pressed on each look beat PPO, recurrent PPO and a 4B LLM. In a real app, the equivalent is a record of which screens and controls the agent has already tried, kept outside the model and fed back in.
- Screens that look alike are the normal case. Dynamic content, popups and banners make a screenshot a poor guide to where you are. An agent that acts on the current view alone will repeat itself, which is what greedy PPO did here.
- A learned recurrent policy is not a substitute for explicit memory at small training budgets. The recurrent agents in this repo had a hidden state and still didn't use it as well as a counter. A longer run might change that; I haven't tested it.
- An LLM agent with a conversation history is not the same as one with a structured record. The 4B model got 41% on 40 episodes and often ran out of steps. Writing the heuristic's strategy into the prompt helped little in a 22-episode run, which is too small to conclude from.

## How to evaluate an agent fairly

- Report sampled and greedy behaviour separately. The same trained policies scored 63-67% sampled and 20-50% greedy here, and a greedy-only evaluation would have told a very different story in each direction.
- Test on apps, or generated app graphs, the agent was not trained on, and fix the test set so every method plays the same episodes, including the same popups.
- Include a random agent and a short hand-written heuristic. If the learned agent can't beat them, the comparison is not telling you about learning.
- Give an oracle score as a ceiling, so a reader can see how much room there is.
- Use several training seeds and report intervals. Differences of a few points between single runs were within the noise in this repo.
- Say how much each agent costs per episode. The LLM agent took about 75 s per episode on a laptop; the heuristic is instant.

## What it doesn't tell you

Real apps have far more actions and far more varied screens, with text and layout that a vision or language model can use. This environment has none of that. It tests exploration under aliasing and popups only.
