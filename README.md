# cartpole-lora

CartPole LoRA for Muse Glimmer, decider-style: a typed two-option
decision scored from first-token logprobs. No generation, no parsing.

- Documentation: `docs/` — render with `quarto render docs/`
  (HTML, EPUB, PDF).
- Adapter: `adapter_down51/` (BF16 PEFT, rank 16 on layer 51
  `down_proj`). Measured: 0.477 → 0.523 held-out, preliminary.
- Data: release `v1` (train / validation / test, `prompt.txt`).

The production quadlet serves the base model only; load the adapter in
a separate LoRA-build instance with `--lora adapter_down51/`.
