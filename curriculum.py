"""Frontier tracking for the decider-form curriculum.

Records stage evaluations in curriculum_log.jsonl and reports the current
frontier: the highest stage that has cleared the promotion bar twice.
"""
import json, os

LOG = "curriculum_log.jsonl"
PROMOTION_BAR = 0.90
DEMOTION_BAR = 0.60

def record(stage, accuracy, ece=None, latency_ms=None):
    with open(LOG, "a") as f:
        f.write(json.dumps({"stage": stage, "accuracy": accuracy,
                            "ece": ece, "latency_ms": latency_ms}) + "\n")

def frontier():
    if not os.path.exists(LOG):
        return -1
    history = {}
    with open(LOG) as f:
        for line in f:
            entry = json.loads(line)
            history.setdefault(entry["stage"], []).append(entry["accuracy"])
    current = -1
    for stage in sorted(history):
        accs = history[stage]
        if len(accs) >= 2 and accs[-1] >= PROMOTION_BAR and accs[-2] >= PROMOTION_BAR:
            current = stage
        elif accs and accs[-1] < DEMOTION_BAR:
            current = min(current, stage - 1)
    return current

if __name__ == "__main__":
    print("frontier stage:", frontier())
