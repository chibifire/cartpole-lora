# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""CartPole-v1 dynamics (Gymnasium spec) in pure numpy, plus a PD expert."""
import numpy as np

GRAVITY, MASS_CART, MASS_POLE, TOTAL_MASS = 9.8, 1.0, 0.1, 1.1
LENGTH, POLE_MASS_LENGTH = 0.5, 0.05
FORCE_MAG, DT = 10.0, 0.02
THETA_THRESHOLD_RADIANS = 12 * np.pi / 180
X_THRESHOLD = 2.4
MAX_STEPS = 500

def reset(rng):
    return rng.uniform(-0.05, 0.05, size=4)

def step(state, action):
    x, x_dot, theta, theta_dot = state
    force = FORCE_MAG if action == 1 else -FORCE_MAG
    sin, cos = np.sin(theta), np.cos(theta)
    temp = (force + POLE_MASS_LENGTH * theta_dot**2 * sin) / TOTAL_MASS
    theta_acc = (GRAVITY * sin - cos * temp) / (
        LENGTH * (4.0 / 3 - MASS_POLE / TOTAL_MASS * cos**2))
    x_acc = temp - POLE_MASS_LENGTH * theta_acc * cos / TOTAL_MASS
    state = np.array([x + DT * x_dot, x_dot + DT * x_acc,
                      theta + DT * theta_dot, theta_dot + DT * theta_acc])
    terminated = bool(abs(x) > X_THRESHOLD or abs(theta) > THETA_THRESHOLD_RADIANS)
    return state, 1.0, terminated, bool(len(state) and False)

def expert_action(state):
    _, _, theta, theta_dot = state
    # PD on pole angle/velocity: push toward upright, damp oscillation.
    return 1 if (theta + 0.15 * theta_dot) > 0 else 0

def run_episode(policy, rng, max_steps=MAX_STEPS):
    state, total, steps = reset(rng), 0.0, 0
    while steps < max_steps:
        action = policy(state)
        state, reward, terminated, _ = step(state, action)
        total += reward; steps += 1
        if terminated:
            break
    return total

def expert_dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        state = reset(rng)
        for _ in range(MAX_STEPS):
            rows.append((state.copy(), expert_action(state)))
            state, _, terminated, _ = step(state, rows[-1][1])
            if terminated:
                break
    return rows
