# Resume: cartpole-lora

Parked 2026-12-27. State: committed locally at `f414ad5`; the last
push to GitHub `main` failed on DNS (no default route), so the remote
is behind by three commits (`06570bf`, `f414ad5`, and the adapter
promotion). Push once connectivity returns.

## Where each part stands

- **Policy:** not solved. Static scores 0.920 held-out / 0.9167
  validation / 0.8333 test. Closed loop (5 episodes, seed 42, max
  500 steps): mean 35.6 vs base 10.6. Shipped adapter is
  `adapter_down51/` (rank 8, warm-start DAgger fine-tune).
- **DAgger rounds:** round 1 (base-model states) regressed to mean
  20.2; round 2 (from-scratch) regressed to 10.2; warm-start rounds
  improved to 35.6. Next: collect from the shipped adapter, warm-start
  again at `lr=1e-5`.
- **Documentation:** Quarto set in `docs/`, renders HTML/EPUB/PDF.
- **Data:** release `v1` on GitHub; DAgger data in `dagger*_data.jsonl`
  and `features_dagger*.npz` (in `tools/` of this park).

## Rulings that bind the next person

- Do not start `qengine-lora` or anything else on the 4090 without
  asking first. The 3090 server (port 8135) is the default.
- Spell out abbreviations and use snake_case in code.
- No answer prefill; thinking off; read the answer-token logprobs
  after the forced thinking close (`max_tokens: 64`).

## Needs

- `GLIMMER_INT4` (default `~/models/Muse-Glimmer-1.5-30B-Uncensored-Heretic-INT4`)
- `GLIMMER_BF16` (default `~/models/glimmer-bf16-train`) — not in the
  park; dequantize from `GLIMMER_INT4` with `src/dequantize.py`.
- QEngine LoRA build at `~/models/qengine-glimmer-lora/` for served
  adapter evaluation; container image `ghcr.io/bpx03/qengine:2.7.1`.

## Restore

```sh
cd /mnt/FIRE202610/5-repository/bundles/cartpole-lora-parked-20261227/git
git init restore && cd restore && git bundle verify ../cartpole-lora.bundle
git clone ../cartpole-lora.bundle .  # then check out f414ad5
cp -a ../tools/* ../../..  # adapters, data, features
```

Resume: collect DAgger states from the shipped adapter on port 8139,
extract features, warm-start fine-tune, re-evaluate closed-loop.
