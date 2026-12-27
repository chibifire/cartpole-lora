# cartpole-lora
CartPole LoRA for Muse Glimmer (decider-style, last-layer down_proj)

Decider-style CartPole play: the state is presented as a typed two-option
decision and scored from the first-token logprobs for "0" and "1". No
generation, no parsing, no answer prefill.

## Running Glimmer in decider mode (QEngine)

The served model is `muse-glimmer-1.5-30b-qengine` on
`http://127.0.0.1:8135/v1`. QEngine owns tokenization: it loads
`tokenizer.json` and renders the model's own `chat_template.jinja`
server-side, so send plain text only.

Every decider request must use:

```json
{
  "model": "muse-glimmer-1.5-30b-qengine",
  "messages": [{"role": "user", "content": "<state + typed question>"}],
  "chat_template_kwargs": {"enable_thinking": false},
  "max_tokens": 1,
  "temperature": 0,
  "logprobs": true,
  "top_logprobs": 2
}
```

`thinking_budget: 0` or `reasoning_effort: "none"` are equivalent ways to
turn thinking off. Take the first-token top_logprobs for `"0"` / `"1"` and
softmax over those two tokens only.

Rules:

- **No prefill.** Seed no assistant reply; the prompt is the data and the
  decision is the readout at the last prompt position.
- **Thinking off, always.** With thinking on, the readout is taken after
  generated reasoning, not at the decision position.
- **`max_tokens: 1`.** Larger values read the readout after generation has
  started.
- **No JSON-schema mask for digits.** `response_format` constrains to JSON
  syntax (quote first), not directly to a digit token. Use the plain
  logprobs readout.
- **LoRA needs its own instance.** The production quadlet mounts the base
  build with no `--lora`. Load an adapter only in a separate instance of
  the LoRA build with `--lora <adapter dir>`; never assume the running
  service has it.

`decide.py` as committed still uses `max_tokens: 32` with thinking on; fix
that to the shape above before trusting any number from it. The parity
gates (local zero-adapter logit-gap reproduction, then served-model gap
with thinking off, comparing the *difference* not absolute logprobs)
must pass before training. See `CURRICULUM.md`.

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

## Data and release

Training data is gitignored locally and published as release `v1`:

- `train_data.jsonl` — 3000 examples (seed 0, 60 episodes)
- `features_down51.npz` — 1500 extracted features (`r`, `down_in`, `answer`)
- `val_data.jsonl` / `features_val51.npz` — validation, 600 rows, fresh seed 1000
- `test_data.jsonl` / `features_test51.npz` — test, 600 rows, fresh seed 2000
- `train_50.jsonl` — 50-example subset
- `prompt.txt` — the exact prompt template used for every split

Splits are by episode seed, not by row. Regenerate validation/test with
`scripts/make_splits.py`; extract their features with
`extract_features.py <limit> <in.jsonl> <out.npz>`.

## Curriculum

See `CURRICULUM.md`: one cumulative adapter, grown stage by stage with
replay. Promotion uses the chance-adjusted score (Wilson lower bound on
accuracy, mapped through the majority-baseline adjustment) on two
disjoint seed sets, with ECE ≤ 0.05.

## Layout

- `cartpole.py`, `decide.py` — environment and decide-style evaluation
- `extract_features.py` — frozen-feature extraction (last-layer `down_proj`)
- `train_down.py` — exact-backward `down_proj` LoRA training
- `scripts/make_data.py`, `scripts/make_splits.py` — train / validation / test generation
- `kernels/` — LeanSlang training kernels (`mm_fwd`, `mm_bwd_*`,
  `rmsnorm_fwd`, `adam_step`)
- `scripts/train.cpp` — full-model reference driver
- `CURRICULUM.md`, `curriculum.py` — frontier tracking
