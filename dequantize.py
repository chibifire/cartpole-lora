# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Dequantize the packed INT4 Glimmer checkpoint to bf16 safetensors."""
import json, os
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

SRC = Path(os.environ.get("GLIMMER_INT4", Path.home() / "models" / "Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4"))
OUT = Path(os.environ.get("GLIMMER_BF16", Path.home() / "models" / "glimmer-bf16-train"))

def unpack4(packed, groups):
    even = packed & 0x0F
    odd = packed >> 4
    return torch.stack([even, odd], dim=-1).reshape(packed.shape[0], -1)

def dequant_lm(packed, scale, offset):
    q = unpack4(packed, 256).float()
    n, k = q.shape
    return ((q.reshape(n, k // 256, 256) + offset.float()[:, :, None])
            * scale.float()[:, :, None]).reshape(n, k).to(torch.bfloat16)

def dequant_vision4(packed, scale, mn):
    q = unpack4(packed, 32).float()
    n, k = q.shape
    return (q.reshape(n, k // 32, 32) * scale.float()[:, :, None]
            + mn.float()[:, :, None]).reshape(n, k).to(torch.bfloat16)

def dequant_vision8(w, scale):
    n, k = w.shape
    return (w.float().reshape(n, k // 32, 32)
            * scale.float()[:, :, None]).reshape(n, k).to(torch.bfloat16)

state = {}
for shard in ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
              "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"]:
    state.update(load_file(str(SRC / shard)))

out = {}
packed_keys = [k for k in state if k.endswith(".weight_packed")]
for base in sorted({k[:-len(".weight_packed")] for k in packed_keys}):
    packed = state[base + ".weight_packed"]
    if base.startswith("model.vision_tower"):
        out[base + ".weight"] = dequant_vision4(packed, state[base + ".weight_scale"],
                                                state[base + ".weight_min"])
    else:
        out[base + ".weight"] = dequant_lm(packed, state[base + ".weight_scale"],
                                           state[base + ".weight_offset"])
    del state[base + ".weight_packed"], state[base + ".weight_scale"]
    if base in state and base + ".weight_min" in state:
        pass
    state.pop(base + ".weight_min", None)
    state.pop(base + ".weight_offset", None)

for base in sorted({k[:-len(".weight")] for k in state if k.endswith(".weight") and state[k].dtype == torch.int8}):
    out[base + ".weight"] = dequant_vision8(state.pop(base + ".weight"), state.pop(base + ".weight_scale"))

for k, v in state.items():
    out[k] = v.to(torch.bfloat16) if v.dtype == torch.float32 else v

OUT.mkdir(parents=True, exist_ok=True)
# Split into 2 shards for safety.
keys = sorted(out)
half = len(keys) // 2
save_file({k: out[k] for k in keys[:half]}, str(OUT / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
save_file({k: out[k] for k in keys[half:]}, str(OUT / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
index = {"metadata": {"total_size": int(sum(v.nbytes for v in out.values()))},
         "weight_map": {k: ("model-00001-of-00002.safetensors" if k in keys[:half] else "model-00002-of-00002.safetensors") for k in keys}}
(OUT / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))
for name in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "chat_template.jinja", "processor_config.json"]:
    p = SRC / name
    if p.exists():
        (OUT / name).write_text(p.read_text())
print(f"dequantized {len(keys)} tensors -> {OUT}")
