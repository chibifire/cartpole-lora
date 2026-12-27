# cartpole-lora
CartPole LoRA for Muse Glimmer (decider-style, last-layer down_proj)

Decider-style CartPole play: the state is presented as a typed two-option
decision and scored from the first-token logprobs for "0" and "1". No
generation, no parsing.

## Measured result

Trained on 1500 expert demonstrations (80/20 split), LoRA rank 16 on
layer 51's `down_proj` only, frozen INT4 base, 30 epochs of Adam on the
two-option loss:

- Held-out decision accuracy: 0.477 (zero-B baseline) → 0.523 (corrected
  post-feedforward norm + final-norm eps; preliminary — this is behaviour
  cloning on cached features, not yet episode play)
- Adapter: `adapter_down51/` (BF16 PEFT format, `lora_A` 16×19968,
  `lora_B` 6656×16)

The full-model driver in `scripts/train.cpp` is a reference implementation
only; the trained adapter comes from `train_down.py` on cached frozen
features from `extract_features.py`.

## Curriculum

See `CURRICULUM.md`: one cumulative adapter, grown stage by stage with
replay. Promotion uses the chance-adjusted score (Wilson lower bound on
accuracy, mapped through the majority-baseline adjustment) on two
disjoint seed sets, with ECE ≤ 0.05.

## Layout

- `cartpole.py`, `decide.py` — environment and decide-style evaluation
- `extract_features.py` — frozen-feature extraction (last-layer `down_proj`)
- `train_down.py` — exact-backward `down_proj` LoRA training
- `kernels/` — LeanSlang training kernels (`mm_fwd`, `mm_bwd_*`,
  `rmsnorm_fwd`, `adam_step`)
- `scripts/train.cpp` — full-model reference driver
- `CURRICULUM.md`, `curriculum.py` — frontier tracking
