# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Extract frozen features for last-layer down_proj low-rank adaptation training.

For each training example, run the Glimmer backbone once and cache, at the
last prompt position only:
  residual = residual stream entering the MLP (pre_feedforward_layernorm input)
  down_input = SwiGLU(gate, up) output (down_proj input)
Both are exactly the inputs a down_proj LoRA needs; everything below the
last layer is frozen, so this is exact, not an approximation.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, BitsAndBytesConfig

input_path = sys.argv[2] if len(sys.argv) > 2 else "train_data.jsonl"
output_path = sys.argv[3] if len(sys.argv) > 3 else "features_down51.npz"

def main(limit=1500):
    rows = [json.loads(l) for l in open(input_path)][:limit]
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type='nf4')
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        os.environ.get("GLIMMER_BF16", str(Path.home() / "models" / "glimmer-bf16-train")), quantization_config=cfg,
        device_map="cuda:0")
    model.eval()
    layer = model.model.language_model.layers[-1]
    feature_cache = {}
    def hook_down(mod, args, kwargs):
        feature_cache['down_in'] = args[0][0, -1].detach().float().cpu()
    def hook_norm(mod, args, kwargs, out):
        feature_cache['r'] = args[0][0, -1].detach().float().cpu()
    layer.mlp.down_proj.register_forward_pre_hook(hook_down, with_kwargs=True)
    layer.pre_feedforward_layernorm.register_forward_hook(hook_norm, with_kwargs=True)
    residuals, down_inputs, answers = [], [], []
    t0 = time.time()
    for i, row in enumerate(rows):
        ids = torch.tensor([row['prompt_ids']], device='cuda:0')
        with torch.no_grad():
            model(input_ids=ids)
        residuals.append(feature_cache['r'].numpy()); down_inputs.append(feature_cache['down_in'].numpy())
        answers.append(row['answer_id'])
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(output_path, r=np.stack(residuals), down_in=np.stack(down_inputs), answer=np.array(answers))
    print(f"saved {output_path}: residual {residuals[0].shape}, down_input {down_inputs[0].shape}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
