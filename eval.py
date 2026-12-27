import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from cartpole import run_episode, reset, step, expert_action
import numpy as np

API = "http://127.0.0.1:8135/v1/chat/completions"

def ask(state):
    prompt = (
        "CartPole: keep the pole upright. State (cart position, cart velocity, "
        f"pole angle, pole angular velocity) = ({state[0]:.3f}, {state[1]:.3f}, "
        f"{state[2]:.3f}, {state[3]:.3f}). Pole angle 0 is upright. "
        "Reply with exactly one digit: 0 to push left, 1 to push right."
    )
    body = json.dumps({"model": "muse-glimmer-1.5-30b-qengine",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 8, "temperature": 0}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        reply = json.loads(r.read())["choices"][0]["message"].get("content", "")
    digits = [c for c in reply if c in "01"]
    return int(digits[0]) if digits else 1

def eval_policy(policy, n_episodes, seed):
    rng = np.random.default_rng(seed)
    scores = [run_episode(policy, rng) for _ in range(n_episodes)]
    return scores

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    policy = ask if mode == "baseline" else expert_action
    scores = eval_policy(policy, n, seed=42)
    print(f"{mode}: episodes={scores} mean={np.mean(scores):.1f} max={max(scores)}")
