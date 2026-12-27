# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# SPDX-License-Identifier: MIT

"""CartPole version 1 dynamics (Gymnasium specification) in pure numpy, plus a proportional-derivative expert."""
import numpy as np

gravity, mass_cart, mass_pole, total_mass = 9.8, 1.0, 0.1, 1.1
length, pole_mass_length = 0.5, 0.05
force_magnitude, time_step = 10.0, 0.02
pole_angle_threshold_radians = 12 * np.pi / 180
cart_position_threshold = 2.4
maximum_steps = 500

def reset(rng):
    return rng.uniform(-0.05, 0.05, size=4)

def step(state, action):
    x, x_dot, theta, theta_dot = state
    force = force_magnitude if action == 1 else -force_magnitude
    sin, cos = np.sin(theta), np.cos(theta)
    temp = (force + pole_mass_length * theta_dot**2 * sin) / total_mass
    theta_acc = (gravity * sin - cos * temp) / (
        length * (4.0 / 3 - mass_pole / total_mass * cos**2))
    x_acc = temp - pole_mass_length * theta_acc * cos / total_mass
    state = np.array([x + time_step * x_dot, x_dot + time_step * x_acc,
                      theta + time_step * theta_dot, theta_dot + time_step * theta_acc])
    terminated = bool(abs(x) > cart_position_threshold or abs(theta) > pole_angle_threshold_radians)
    return state, 1.0, terminated, bool(len(state) and False)

def expert_action(state):
    _, _, theta, theta_dot = state
    # proportional-derivative on pole angle/velocity: push toward upright, damp oscillation.
    return 1 if (theta + 0.15 * theta_dot) > 0 else 0

def run_episode(policy, rng, maximum_steps=maximum_steps):
    state, total, steps = reset(rng), 0.0, 0
    while steps < maximum_steps:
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
        for _ in range(maximum_steps):
            rows.append((state.copy(), expert_action(state)))
            state, _, terminated, _ = step(state, rows[-1][1])
            if terminated:
                break
    return rows
