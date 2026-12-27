# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Generate validation and test decide-style data from fresh expert seeds.

Disjoint from train_data.jsonl (seed 0, 60 episodes). Validation uses seed
1000 and test uses seed 2000, so no trajectory appears in two splits.
Same prompt format and subsampling as scripts/make_data.py.
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
from cartpole import expert_dataset
from transformers import AutoTokenizer

from pathlib import Path
tok = AutoTokenizer.from_pretrained(
    os.environ.get("GLIMMER_INT4", Path.home() / "models" / "Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4"))
PROMPT = (
    "CartPole: keep the pole upright. State (cart position, cart velocity, "
    "pole angle, pole angular velocity) = ({x:.3f}, {xd:.3f}, {th:.3f}, {thd:.3f}). "
    "Pole angle 0 is upright. Reply with exactly one digit: 0 to push left, 1 to push right."
)

def make(seed, out, limit=600):
    rows = expert_dataset(20, seed=seed)
    out_rows = []
    for state, action in rows[::3][:limit]:
        ids = tok(PROMPT.format(cart_position=state[0], cart_velocity=state[1], pole_angle=state[2], pole_angular_velocity=state[3]),
                  add_special_tokens=True)["input_ids"]
        out_rows.append({"prompt_ids": ids,
                         "answer_id": tok(str(action), add_special_tokens=False)["input_ids"][0],
                         "action": action})
    with open(out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out_rows)} examples to {out}; answer ids:",
          sorted({r['answer_id'] for r in out_rows}),
          "prompt len range:", min(len(r['prompt_ids']) for r in out_rows),
          max(len(r['prompt_ids']) for r in out_rows))

if __name__ == "__main__":
    make(1000, "val_data.jsonl")
    make(2000, "test_data.jsonl")
