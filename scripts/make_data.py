# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Generate decide-style training data: tokenized prompts from the expert."""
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
rows = expert_dataset(60)
out = []
for state, action in rows[::3][:3000]:
    ids = tok(PROMPT.format(cart_position=state[0], cart_velocity=state[1], pole_angle=state[2], pole_angular_velocity=state[3]),
              add_special_tokens=True)["input_ids"]
    out.append({"prompt_ids": ids, "answer_id": tok(str(action), add_special_tokens=False)["input_ids"][0],
                "action": action})
with open("train_data.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(out)} examples; answer ids:", sorted({r['answer_id'] for r in out}),
      "prompt len range:", min(len(r['prompt_ids']) for r in out), max(len(r['prompt_ids']) for r in out))
