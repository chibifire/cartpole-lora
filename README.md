# cartpole-lora

CartPole LoRA for Muse Glimmer, decider-style: a typed two-option
decision scored from first-token logprobs. No generation, no parsing.

- Documentation: `docs/` — render with `quarto render docs/`
  (HTML, EPUB, PDF).
- Adapter: `adapter_down51/` (BF16 PEFT, rank 8 on layer 51
  `down_proj`, `lr=3e-4`, 240 epochs). Measured: 0.477 baseline →
  0.920 held-out on the last 300 of `features_down51.npz`; 0.9167
  validation / 0.8333 test on the fresh-seed splits.
- Data: release `v1` (train / validation / test, `prompt.txt`).

The production quadlet serves the base model only; load the adapter in
a separate LoRA-build instance with `--lora adapter_down51/`.
