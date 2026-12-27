# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Extract frozen features for last-layer down_proj LoRA training.

For each training example, run the Glimmer backbone once and cache, at the
last prompt position only:
  r        = residual stream entering the MLP (pre_feedforward_layernorm input)
  down_in  = SwiGLU(gate, up) output (down_proj input)
Both are exactly the inputs a down_proj LoRA needs; everything below the
last layer is frozen, so this is exact, not an approximation.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, BitsAndBytesConfig

IN = sys.argv[2] if len(sys.argv) > 2 else "train_data.jsonl"
OUT = sys.argv[3] if len(sys.argv) > 3 else "features_down51.npz"

def main(limit=1500):
    rows = [json.loads(l) for l in open(IN)][:limit]
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type='nf4')
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        os.environ.get("GLIMMER_BF16", str(Path.home() / "models" / "glimmer-bf16-train")), quantization_config=cfg,
        device_map="cuda:0")
    model.eval()
    layer = model.model.language_model.layers[-1]
    cache = {}
    def hook_down(mod, args, kwargs):
        cache['down_in'] = args[0][0, -1].detach().float().cpu()
    def hook_norm(mod, args, kwargs, out):
        cache['r'] = args[0][0, -1].detach().float().cpu()
    layer.mlp.down_proj.register_forward_pre_hook(hook_down, with_kwargs=True)
    layer.pre_feedforward_layernorm.register_forward_hook(hook_norm, with_kwargs=True)
    R, D, A = [], [], []
    t0 = time.time()
    for i, row in enumerate(rows):
        ids = torch.tensor([row['prompt_ids']], device='cuda:0')
        with torch.no_grad():
            model(input_ids=ids)
        R.append(cache['r'].numpy()); D.append(cache['down_in'].numpy())
        A.append(row['answer_id'])
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(OUT, r=np.stack(R), down_in=np.stack(D), answer=np.array(A))
    print(f"saved {OUT}: r {R[0].shape}, down_in {D[0].shape}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
