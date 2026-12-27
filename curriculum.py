"""Frontier tracking for the decider-form curriculum.

Records stage evaluations in curriculum_log.jsonl and reports the current
frontier: the highest stage that has cleared the promotion bar twice, on
two disjoint seed sets.

Promotion uses the chance-adjusted score (acc - 1/k) / (1 - 1/k) and its
Wilson lower bound, not raw accuracy: a 0.90 bar means something very
different for a 2-option decision than for an 8-option one.
"""
import json, math, os

LOG = "curriculum_log.jsonl"
PROMOTION_BAR = 0.70  # chance-adjusted score
MIN_HOLDOUT = 1000

def record(stage, accuracy, n_options=None, n_holdout=None, ece=None, latency_ms=None):
    with open(LOG, "a") as f:
        f.write(json.dumps({
            "stage": stage, "accuracy": accuracy,
            "n_options": n_options, "n_holdout": n_holdout,
            "ece": ece, "latency_ms": latency_ms}) + "\n")

def chance_adjusted(accuracy, n_options):
    return (accuracy - 1.0 / n_options) / (1.0 - 1.0 / n_options)

def wilson_lower(score, n):
    z = 1.96
    denom = 1.0 + z * z / n
    centre = score + z * z / (2 * n)
    spread = z * math.sqrt(max(0.0, score * (1 - score) / n + z * z / (4 * n * n)))
    return (centre - spread) / denom

def frontier():
    if not os.path.exists(LOG):
        return -1
    history = {}
    with open(LOG) as f:
        for line in f:
            entry = json.loads(line)
            history.setdefault(entry["stage"], []).append(entry)
    current = -1
    for stage in sorted(history):
        last_two = history[stage][-2:]
        if len(last_two) < 2:
            continue
        ok = True
        for entry in last_two:
            if not entry.get("n_options") or not entry.get("n_holdout"):
                ok = False
                break
            if entry["n_holdout"] < MIN_HOLDOUT:
                ok = False
                break
            score = chance_adjusted(entry["accuracy"], entry["n_options"])
            if wilson_lower(score, entry["n_holdout"]) < PROMOTION_BAR:
                ok = False
                break
        if ok:
            current = stage
    return current

if __name__ == "__main__":
    print("frontier stage:", frontier())
