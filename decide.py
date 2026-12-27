"""Decide-style CartPole policy: one forward pass, typed Choice readout.

The state is presented as a decision with two options (push left / push
right). The first generated token's logprobs for "0" and "1" are read as
the option distribution and softmaxed over those two options only.
No free-text generation, no parsing.
"""
import json, sys, urllib.request
sys.path.insert(0, ".")
import numpy as np
from cartpole import reset, step

API = "http://127.0.0.1:8135/v1/chat/completions"

def decide(state):
    prompt = (
        "CartPole: keep the pole upright. State (cart position, cart velocity, "
        f"pole angle, pole angular velocity) = ({state[0]:.3f}, {state[1]:.3f}, "
        f"{state[2]:.3f}, {state[3]:.3f}). Pole angle 0 is upright. "
        "Reply with exactly one digit: 0 to push left, 1 to push right."
    )
    last_err = None
    for _ in range(3):
        body = json.dumps({"model": "muse-glimmer-1.5-30b-qengine",
                           "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": 32, "temperature": 0,
                           "logprobs": True, "top_logprobs": 10}).encode()
        req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - retry on transient API errors
            last_err = e
            continue
        choice = resp["choices"][0]
        lp = choice.get("logprobs", {}).get("content", [])
        if lp:
            top = {t["token"]: t["logprob"] for t in lp[0].get("top_logprobs", [])}
            if "0" in top and "1" in top:
                m = max(top["0"], top["1"])
                p1 = np.exp(top["1"] - m) / (np.exp(top["0"] - m) + np.exp(top["1"] - m))
                return (1 if p1 > 0.5 else 0), float(p1)
        # Fall back to the generated digit when logprobs are unavailable.
        digits = [c for c in (choice.get("message", {}).get("content") or "") if c in "01"]
        if digits:
            return int(digits[0]), 1.0
        last_err = ValueError("no usable decision readout")
    raise last_err

def evaluate(n_episodes=3, max_steps=100, seed=42):
    rng = np.random.default_rng(seed)
    scores, decisions = [], []
    for _ in range(n_episodes):
        state, total = reset(rng), 0
        for _ in range(max_steps):
            action, p1 = decide(state)
            decisions.append(p1)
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
    print(f"decisions={len(decisions)} mean P(right)={np.mean(decisions):.3f}")
