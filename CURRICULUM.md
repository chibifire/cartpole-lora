# Frontier Learning Curriculum (decider form)

Every task is a typed decision: a state, a question with a fixed option set,
and a one-pass probability distribution over the options. No generation, no
parsing, no open-ended answers. Scoring is decision accuracy plus calibration
error (ECE) on held-out states.

## Frontier rule

The frontier is the hardest stage the model still clears. Train only at the
frontier. A stage is promoted when held-out decision accuracy is at least
0.90 on two consecutive evaluations; it is demoted when accuracy drops below
0.60. Stages below the frontier are regression checks only, run once per day.

## Stages

| Stage | Environment | Decision form | Options |
|---|---|---|---|
| 0 | CartPole sign | Noul | "pole angle > 0?" (yes/no) |
| 1 | CartPole | Choice | push left / push right |
| 2 | CartPole + distractors | Choice | push left / push right / hold / wait |
| 3 | CartPole urgency | Score | 1–5 urgency level |
| 4 | CartPole history | Choice | push left / push right, from 2-step history |
| 5 | LunarLander | Choice | main engine / left / right / do nothing |
| 6 | Breakout / Pong (rendered) | Choice | move left / move right / launch |
| 7 | GGA sample games | Choice | typed browser actions |

## Training

One cumulative adapter (rank 16, INT4 base frozen), grown stage by stage.
Each stage trains the same adapter on fresh expert decisions with replay
of earlier stages mixed in, so one adapter serves the whole frontier.
Adapters are snapshotted at each promotion for regression checks.

Option labels are single tokens with thinking off, so every stage is
scored by one decision readout.

## Measurement

- Decision accuracy on held-out states (promotion bar 0.90).
- ECE over the option distribution (target < 0.05).
- Decision latency (ms per one-pass decision).
