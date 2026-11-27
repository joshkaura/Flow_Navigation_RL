from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from .env import N_ACTIONS, N_LOOKS
from .evaluate import episode_specs

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LOOK_NAMES = "ABCDEF"

SYSTEM = f"""You are an agent testing a mobile app. You must reach the app's goal screen within a step budget.
Each step you see the current screen and press one of {N_ACTIONS} buttons, numbered 0 to {N_ACTIONS - 1}.
Rules:
- A screen is shown only by its look, a letter from A to {LOOK_NAMES[N_LOOKS - 1]}. Different screens can share a look.
- What a button does depends on the screen, and you cannot see it. A button may keep you on the same screen, take you back, or take you forward. The same button on the same screen always does the same thing.
- Some screens are traps. Reaching one ends the run as a failure. You cannot tell them apart in advance.
- Sometimes a popup covers the screen for one or two steps. It either hides the screen or shows a wrong one. Any button pressed during a popup is ignored.
- You are told which button you pressed on the previous step.
Use the history of this conversation to avoid repeating buttons that did nothing. Reply with JSON: {{"notes": "<one or two short sentences: which buttons you have tried on this look and what happened>", "button": <number>}}."""

HINT = (
    "\nStrategy: on each look, press the button you have pressed least often on that look so far, "
    "and prefer buttons you have not tried yet. Do not repeat a button that did not change the screen."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string", "maxLength": 200},
        "button": {"type": "integer", "enum": list(range(N_ACTIONS))},
    },
    "required": ["notes", "button"],
}


def chat(model: str, messages: list, think: bool = False, timeout: float = 600) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "format": SCHEMA,
        "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 120},
    }
    req = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def render(obs: np.ndarray, max_steps: int) -> str:
    step = int(round(obs[N_LOOKS + 1 + N_ACTIONS] * max_steps))
    prev = obs[N_LOOKS + 1 : N_LOOKS + 1 + N_ACTIONS]
    prev_txt = f"button {int(prev.argmax())}" if prev.any() else "none (first step)"
    head = f"Step {step + 1} of {max_steps}. Previous button pressed: {prev_txt}."
    if obs[N_LOOKS] > 0:
        return f"{head} A popup hides the screen."
    return f"{head} Screen look: {LOOK_NAMES[int(obs[:N_LOOKS].argmax())]}."


class LLMPolicy:
    name = "llm"

    def __init__(self, model: str, hint: bool = False):
        self.model, self.hint = model, hint
        self.stats = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "call_s": 0.0, "invalid": 0}
        self.rng = np.random.default_rng(0)

    def reset(self, env):
        self.max_steps = env.unwrapped.family.max_steps
        self.messages = [{"role": "system", "content": SYSTEM + (HINT if self.hint else "")}]

    def act(self, obs, deterministic=True):
        self.messages.append({"role": "user", "content": render(obs, self.max_steps)})
        t0 = time.perf_counter()
        r = chat(self.model, self.messages)
        self.stats["call_s"] += time.perf_counter() - t0
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += r.get("prompt_eval_count", 0)
        self.stats["output_tokens"] += r.get("eval_count", 0)
        content = r["message"]["content"]
        try:
            a = int(json.loads(content)["button"])
            assert 0 <= a < N_ACTIONS
        except Exception:
            self.stats["invalid"] += 1
            a = int(self.rng.integers(N_ACTIONS))
            content = json.dumps({"notes": "invalid reply", "button": a})
        self.messages.append({"role": "assistant", "content": content})
        return a


def evaluate_llm(model: str, family: str, n: int, out: Path, hint: bool = False) -> list[dict]:
    from .env import FlowNavEnv

    out.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    specs = episode_specs()[:n]
    env, policy = FlowNavEnv(family), LLMPolicy(model, hint)
    for i in range(len(done), n):
        gs, es = specs[i]
        obs, info = env.reset(options={"graph_seed": gs, "episode_seed": es})
        policy.reset(env)
        policy.stats = {k: type(v)() for k, v in policy.stats.items()}
        t0, finished = time.perf_counter(), False
        while not finished:
            obs, r, term, trunc, info = env.step(policy.act(obs))
            finished = term or trunc
        rec = {
            "family": family,
            "index": i,
            "success": float(info["is_goal"]),
            "failure": float(info["is_failure"]),
            "steps": env.t,
            "latency_s": time.perf_counter() - t0,
            **policy.stats,
        }
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done.append(rec)
        print(family, i, rec["success"], rec["steps"], round(rec["latency_s"], 1), flush=True)
    return done
