# cartpole-lora

CartPole low-rank adaptation (LoRA) for Muse Glimmer, decider-style: a
typed two-option decision scored from first-token logprobs. No
generation, no parsing.

## Current state

- **Adapter:** `adapter_down51/` (brain floating point 16 (BF16)
  parameter-efficient fine-tuning (PEFT), rank 8 on layer 51
  `down_proj`, `lr=3e-4`, 240 epochs, warm-start DAgger fine-tune at
  `lr=1e-5` on adapter-visited states). Static scores: 0.920 held-out
  (last 300 of `features_down51.npz`), 0.9167 validation, 0.8333 test.
- **Closed loop, not solved:** 5 episodes, seed 42, max 500 steps,
  mean 35.6 steps (40, 29, 61, 17, 31) vs base 10.6. The puzzle is
  not solved: no episode survives.
- **Documentation:** `docs/` — render with `quarto render docs/`
  (HTML, EPUB, PDF).
- **Data:** release `v1` (train / validation / test, `prompt.txt`),
  plus DAgger rounds 1–3 in `dagger*_data.jsonl` /
  `features_dagger*.npz` (gitignored locally).

## Layout

- `src/` — `cartpole.py` (dynamics and expert), `decide.py` (served
  readout), `extract_features.py`, `train_down.py`
- `data/prompt.txt` — the exact prompt template for every split
- `scripts/` — `make_data.py`, `make_splits.py` (train / validation /
  test generation)
- `docs/` — Quarto document set

## Serving

The production quadlet serves the base model only. Load the adapter in
a separate LoRA-build instance with `--lora adapter_down51/`. Thinking
off and `max_tokens: 64` are required: the readout is the logprobs of
the answer token after the forced thinking close.
