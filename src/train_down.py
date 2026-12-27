# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""Train LoRA (rank 8) on layer 51's down_proj only, from cached frozen features.

Forward is exact for this slice: out = residual + down_projection_weight @ down_input + scale * B @ (A @ down_input),
then final root mean square norm and the two answer-token head rows. Everything upstream
of down_proj is frozen and already cached in features_down51.npz.
"""
import json, os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

hidden_size, intermediate_size, rank, scale = 6656, 19968, 8, 1.0
learning_rate, epochs = 3e-4, 240
checkpoint_path = os.environ.get("GLIMMER_BF16", str(Path.home() / "models" / "glimmer-bf16-train"))
OUT = "adapter_down51"

def load_tensor(name, device):
    for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        with safe_open(os.path.join(checkpoint_path, shard), framework="pt") as f:
            if name in f.keys():
                return f.get_tensor(name).to(device)
    raise KeyError(name)

def main():
    device = "cuda:0"
    data = np.load("features_down51.npz")
    residual = torch.tensor(data["r"], dtype=torch.float32, device=device)
    down_input = torch.tensor(data["down_in"], dtype=torch.float32, device=device)
    answers = torch.tensor(data["answer"], device=device)
    down_projection_weight = load_tensor("model.language_model.layers.51.mlp.down_proj.weight", dev).float()
    post_feedforward_norm_weight = load_tensor("model.language_model.layers.51.post_feedforward_layernorm.weight", dev).float()
    final_norm_weight = load_tensor("model.language_model.norm.weight", dev).float()
    head_weights_all = load_tensor("lm_head.weight", dev).float()
    head_weights = head_weights_all[[28, 29]].clone()
    target = (answers == 29).long()  # 28 -> left (0), 29 -> right (1)
    number_of_training_examples = int(len(answers) * 0.8)
    torch.manual_seed(0)
    A = torch.randn(rank, intermediate_size, device=device) * 0.02
    B = torch.zeros(hidden_size, rank, device=device)
    A.requires_grad_(True); B.requires_grad_(True)
    opt = torch.optim.Adam([A, B], lr=learning_rate)

    def forward(i0, i1, with_lora=True):
        x = down_input[i0:i1]
        y = x @ down_projection_weight.T
        if with_lora:
            y = y + scale * (x @ A.T @ B.T)
        # Post-feedforward norm is centered: (y * rsqrt(mean(y^2)+epsilon)) * (1 + w), epsilon = post_norm_eps.
        rms_post = torch.sqrt((y * y).mean(-1, keepdim=True) + 1e-8)
        out = residual[i0:i1] + y * (1.0 / rms_post) * (1.0 + post_feedforward_norm_weight)
        # Final norm is plain RMSNorm with scale weight, epsilon = rms_norm_eps.
        rms = torch.sqrt((out * out).mean(-1, keepdim=True) + 1e-5)
        logits = ((out / rms) * final_norm_weight @ head_weights.T) * 0.19611613513818404
        return 20.0 * torch.tanh(logits / 20.0)

    def accuracy(i0, i1, with_lora=True):
        with torch.no_grad():
            return (forward(i0, i1, with_lora).argmax(-1) == target[i0:i1]).float().mean().item()

    print("baseline held-out accuracyuracy:", accuracy(number_of_training_examples, len(answers), with_lora=False))
    for epoch in range(epochs):
        opt.zero_grad()
        logits = forward(0, number_of_training_examples)
        loss = torch.nn.functional.cross_entropy(logits, target[:number_of_training_examples])
        loss.backward(); opt.step()
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch} train_loss {loss.item():.4f} held-out accuracy {accuracy(number_of_training_examples, len(answers)):.3f}")
    print("final held-out accuracyuracy:", accuracy(number_of_training_examples, len(answers)))

    # Export parameter-efficient fine-tuning adapter (down_proj only, layer 51).
    os.makedirs(OUT, exist_ok=True)
    from safetensors.torch import save_file
    def to_brain_floating_point_16(t):
        return t.detach().to(torch.bfloat16).cpu().contiguous()
    save_file({
        "base_model.model.model.language_model.layers.51.mlp.down_proj.lora_A.weight": to_brain_floating_point_16(A),
        "base_model.model.model.language_model.layers.51.mlp.down_proj.lora_B.weight": to_brain_floating_point_16(B),
    }, os.path.join(OUT, "adapter_model.safetensors"), metadata={"format": "pt"})
    json.dump({"peft_type": "LORA", "r": rank, "lora_alpha": rank, "lora_dropout": 0.0,
               "bias": "none", "target_modules": ["down_proj"],
               "base_model_name_or_path": "Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4",
               "task_type": "CAUSAL_LM"}, open(os.path.join(OUT, "adapter_config.json"), "w"), indent=1)
    print("adapter saved to", OUT)

if __name__ == "__main__":
    main()
