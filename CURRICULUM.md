# Frontier Learning Curriculum (decider form)

Every task is a typed decision: a state, a question with a fixed option set,
and a one-pass probability distribution over the options. No generation, no
parsing, no open-ended answers. This follows Mapika/decider: Choice, Score
and Noul questions scored from the decision readout, with a temperature
fitted per answer type by negative log-likelihood. Where a rule-based
checker exists (episode return, environment state) it is the reward; a
learned grader is only for lanes with no closed-form metric.

## Current status

Stage 1 has not been cleared. The measured result is 0.477 (zero-B baseline)
→ 0.523 on 300 held-out examples (standard error ~0.029): no demonstrated
lift. Promotion bars below are chance-adjusted, so a two-option stage is
judged against 0.5, not 0.90.

## Gates (no training)

- **G0 — local parity.** The `train_down.py` forward with zero B must
  reproduce the full HF model's "0"/"1" logit gap on 20+ prompts. This
  checks token ids, the 0.196 logit scale and the softcap.
- **G1 — served parity.** The same gap against QEngine with thinking off
  (`chat_template_kwargs.enable_thinking=false` or `thinking_budget: 0`),
  using `max_tokens: 1` with `top_logprobs`. Compare the logprob difference,
  not absolute logprobs, because masked logprobs may be renormalised.
- **G2 — re-extract at the served answer position.** Features must be
  extracted where the served model decides, not at the raw prompt position.
- **G3 — learnability probe.** Fit linear probes on cached residuals at
  several layers and report train and held-out accuracy. If the expert
  action is not linearly decodable at a layer, an adapter there cannot
  learn it.

## Stages

1. **Noul, read-off.** "Is the pole leaning right?" — can the model read
   the state numbers at all?
2. **Noul, two-feature.** Sign of angle plus angular velocity.
3. **Choice-2.** CartPole expert action.
4. **Choice-k (3–8 options).** MountainCar, Acrobot, LunarLander or a
   gridworld, option order permuted so position is not learnable.
5. **Score (2–10 levels).** Bucketed return-to-go or steps-to-failure,
   scored with ordinal metrics (expected-score MAE).
6. **Multi-question, one pass.** Several typed questions from one state.
7. **History and partial observability.**
8. **Closed loop.** DAgger first, then reward-weighted updates on episode
   return. This is the reinforcement step; everything before it is
   behaviour cloning.
9. **Transfer.** The four Generalist Gaming Agent sample games as Choice
   over their action sets.

## Training

One cumulative adapter (rank 16, INT4 base frozen), grown stage by stage
with replay: roughly 60% frontier, 30% replay, 10% next-stage probe.
Snapshots are taken at each promotion for regression checks. Option labels
are single tokens with thinking off, so every stage is scored by one
decision readout.

## Promotion

- **Chance-adjust against the stronger baseline.** `chance = max(1/k, majority rate)`;
  `score = (acc - chance) / (1 - chance)`. The Wilson lower bound is computed
  on accuracy with `n`, then mapped through the same adjustment. Promote when
  that bound is at least 0.70, on two disjoint seed sets (distinct `seed_set`
  ids), with at least 1,000 held-out decisions each.
- **Calibration.** Fit temperature on a calibration split (at least 50 rows
  per answer type, as in decider's `calibrate.py`) and require ECE ≤ 0.05 on
  the held-out set.
- **Return.** From stage 3 on, also require mean episode return above the
  zero-B baseline on fresh episode seeds.
- **Split by episode seed, not by row.** Eight seeds per judgment, each a
  different problem rather than a repeat.
- **Baselines reported per stage:** majority class, zero-B, and the
  linear probe.
- **First uncleared stage stops the frontier.** A higher stage cannot become
  the frontier while a lower one is uncleared; a recent failure demotes.

## Level search

Stages are seed levels in a buffer, not a fixed order. A level is a
parameter tuple: environment, decision type (Noul/Choice/Score), number of
options, history length, distractor count and state-range difficulty. Levels
are sampled by regret priority, `ρ = 1[s≥1] − s`, averaged per level over a
rolling window of 16 (initialised at 0.5), with an explore fraction of
random levels; informative levels mutate to harder neighbours. Keep a
change only when the frontier success rate rises, and record it in
`CHANGELOG.md`.

## Belief questions

Add verifiable calibration reward: "will the pole fall within N steps?"
as a Noul, scored by log score against simulator outcomes. Pair these
with the decision questions in the same one-pass readout.

## Measurement

- Chance-adjusted score on held-out decisions (Wilson lower bound).
- ECE over the option distribution after temperature fitting.
- Decision latency (ms per one-pass decision).
