# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Frontier tracking for the decider-form curriculum.

Records stage evaluations in curriculum_log.jsonl and reports the current
frontier: the highest stage that has cleared the promotion bar twice, on
two disjoint seed sets, starting from stage 0 with no gaps.

Promotion uses the chance-adjusted score and its Wilson lower bound, not
raw accuracy. The chance baseline is max(1/k, majority rate): the baseline
here was near-constant (P(right) = 0.855), so bare 1/k would inflate the
score on an imbalanced split. Wilson is computed on accuracy with n, then
mapped through (lb - chance) / (1 - chance). A stage also needs ECE <= 0.05
on both evaluations.
"""
import json, math, os

LOG = "curriculum_log.jsonl"
PROMOTION_BAR = 0.70  # chance-adjusted score
MIN_HOLDOUT = 1000
MAX_ECE = 0.05

def record(stage, accuracy, n_options=None, n_holdout=None, majority_rate=None,
           seed_set=None, ece=None, latency_ms=None, episode_return=None,
           baseline_return=None):
    with open(LOG, "a") as f:
        f.write(json.dumps({
            "stage": stage, "accuracy": accuracy,
            "n_options": n_options, "n_holdout": n_holdout,
            "majority_rate": majority_rate, "seed_set": seed_set,
            "ece": ece, "latency_ms": latency_ms,
            "episode_return": episode_return,
            "baseline_return": baseline_return}) + "\n")

def chance_baseline(n_options, majority_rate=None):
    chance = 1.0 / n_options
    if majority_rate is not None:
        chance = max(chance, majority_rate)
    return chance

def chance_adjusted(accuracy, n_options, majority_rate=None):
    chance = chance_baseline(n_options, majority_rate)
    return (accuracy - chance) / (1.0 - chance)

def wilson_lower_accuracy(accuracy, n):
    z = 1.96
    denom = 1.0 + z * z / n
    centre = accuracy + z * z / (2 * n)
    spread = z * math.sqrt(max(0.0, accuracy * (1 - accuracy) / n + z * z / (4 * n * n)))
    return (centre - spread) / denom

def wilson_lower(score, n, n_options, majority_rate=None):
    # Wilson on accuracy first, then map the lower bound through the
    # chance adjustment. Computing Wilson on the adjusted score directly
    # treats a negative adjusted score as a binomial proportion.
    chance = chance_baseline(n_options, majority_rate)
    lb_acc = wilson_lower_accuracy(score, n)
    return (lb_acc - chance) / (1.0 - chance)

def _cleared(entries):
    if len(entries) < 2:
        return False
    last_two = entries[-2:]
    if len({e.get("seed_set") for e in last_two}) != 2:
        return False
    for entry in last_two:
        if not entry.get("n_options") or not entry.get("n_holdout"):
            return False
        if entry["n_holdout"] < MIN_HOLDOUT:
            return False
        if entry.get("ece") is None or entry["ece"] > MAX_ECE:
            return False
        if entry.get("majority_rate") is None:
            return False
        score = chance_adjusted(entry["accuracy"], entry["n_options"], entry.get("majority_rate"))
        if wilson_lower(entry["accuracy"], entry["n_holdout"], entry["n_options"], entry.get("majority_rate")) < PROMOTION_BAR:
            return False
        if entry.get("episode_return") is not None and entry.get("baseline_return") is not None:
            if entry["episode_return"] < entry["baseline_return"]:
                return False
    return True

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
        if stage != current + 1:
            break  # first uncleared stage stops the frontier; no gaps
        if _cleared(history[stage]):
            current = stage
        else:
            break
    return current

if __name__ == "__main__":
    print("frontier stage:", frontier())
