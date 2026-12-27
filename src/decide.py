# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Decide-style CartPole policy: one forward pass, typed Choice readout.

The state is presented as a decision with two options (push left / push
right). The first token's logprobs for "0" and "1" are read as the option
distribution and softmaxed over those two options only.
No free-text generation, no parsing, no answer prefill.
"""
import json, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cartpole import reset, step

api_url = "http://127.0.0.1:8135/v1/chat/completions"
TEMPLATE = (Path(__file__).resolve().parent.parent / "data" / "prompt.txt"
            ).read_text().strip()

def decide(state):
    prompt = TEMPLATE.format(cart_position=state[0], cart_velocity=state[1], pole_angle=state[2], pole_angular_velocity=state[3])
    last_err = None
    for _ in range(3):
        body = json.dumps({"model": "muse-glimmer-1.5-30b-qengine",
                           "messages": [{"role": "user", "content": prompt}],
                           "chat_template_kwargs": {"enable_thinking": False},
                           "max_tokens": 64, "temperature": 0,
                           "logprobs": True, "top_logprobs": 10}).encode()
        req = urllib.request.Request(api_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - retry on transient API errors
            last_err = e
            continue
        choice = resp["choices"][0]
        lp = choice.get("logprobs", {}).get("content", [])
        # Thinking off still emits a forced close before the answer; the
        # decision readout is the logprobs of the answer token, not lp[0].
        for entry in lp:
            if entry.get("token") in ("0", "1"):
                top = {t["token"]: t["logprob"] for t in entry.get("top_logprobs", [])}
                if "0" in top and "1" in top:
                    m = max(top["0"], top["1"])
                    probability_right = np.exp(top["1"] - m) / (np.exp(top["0"] - m) + np.exp(top["1"] - m))
                    return (1 if probability_right > 0.5 else 0), float(probability_right)
        last_err = ValueError("no usable decision readout")
    raise last_err

def evaluate(n_episodes=3, max_steps=100, seed=42):
    rng = np.random.default_rng(seed)
    scores, decisions = [], []
    for _ in range(n_episodes):
        state, total = reset(rng), 0
        for _ in range(max_steps):
            action, probability_right = decide(state)
            decisions.append(probability_right)
            state, _, terminated, _ = step(state, action)
            total += 1
            if terminated:
                break
        scores.append(total)
    return scores, decisions

if __name__ == "__main__":
    scores, decisions = evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else 3,
                                 int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    print(f"decide: episodes={scores} mean={np.mean(scores):.1f}")
    print(f"decisions={len(decisions)} mean probability_right={np.mean(decisions):.3f}")
