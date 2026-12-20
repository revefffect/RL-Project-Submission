import numpy as np
from numba import njit

import physics
from ensemble import base_action, mirror


@njit(cache=True, inline="always")
def next_key(key):
    return (1664525 * key + 1013904223) % 4294967296


@njit(cache=True)
def schedule(branch, horizon, tick):
    forces = np.zeros(horizon, np.int64)
    modes = np.zeros(horizon, np.int64)
    key = 1234567 + 100000 * tick + 89339 * branch
    t = 0
    while t < horizon:
        key = next_key(key)
        duration = 1 + key % 19
        key = next_key(key)
        mode = (key // 18) % 100
        key = next_key(key)
        forced = (key // 451) % 6
        end = min(t + duration, horizon)
        forces[t:end] = forced
        modes[t:end] = mode
        t = end
    return forces, modes


@njit(cache=True)
def candidate_action(obs, weights, branch, forced, mode):
    base = branch % 2
    if branch >= 2:
        if obs[4] < -0.1 and mode < 83:
            return forced
        if mode < 25 + 10 * (branch % 5):
            return forced
    return base_action(obs, weights, base)


@njit(cache=True)
def rollout(obs, memory, weights, kind, branch, forces, modes, horizon, balls):
    mx, my, mvx, mvy = obs[:4] * 10
    bx, by, bvx, bvy = obs[4:8] * 10
    lx, ly, lvx, lvy = obs[8:12] * 10
    lx = -lx
    lvx = -lvx
    bpx = bx
    mem = memory.copy()
    for t in range(horizon):
        student = physics.observation(
            mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, False
        )
        balls[t, :] = student[4:8]
        other = mirror(student)
        a = candidate_action(student, weights, branch, forces[t], modes[t])
        b = physics.net(kind, other, mem)
        mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, _, reward = (
            physics.step(
                mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, 0, a, b
            )
        )
        if reward:
            return reward, t + 1, 0.0
    return 0, horizon, -bx / 24.0


@njit(cache=True)
def plan(obs, memories, weights, params, tick, probabilities):
    horizon = int(params[0])
    budget = int(params[1])
    risk = params[2]
    best = -1e20
    best_branch = 0
    best_forces = np.zeros(horizon, np.int64)
    best_modes = np.zeros(horizon, np.int64)
    best_balls = np.zeros((4, horizon, 4))
    best_lengths = np.zeros(4, np.int64)
    best_wins = 0
    for branch in range(budget):
        forces, modes = schedule(branch, horizon, tick)
        value = 0.0
        worst = 1e20
        wins = 0
        balls = np.zeros((4, horizon, 4))
        lengths = np.zeros(4, np.int64)
        for kind in range(4):
            score, ticks, position = rollout(
                obs,
                memories[kind],
                weights,
                kind,
                branch,
                forces,
                modes,
                horizon,
                balls[kind],
            )
            lengths[kind] = ticks
            q = 0.1 * position
            if score > 0:
                q = 1.0 - 0.5 * ticks / horizon
                wins += 1
            elif score < 0:
                q = -1.0 - 0.3 * (1.0 - ticks / horizon)
            value += q * probabilities[kind]
            worst = min(worst, q)
        value += risk * worst
        if value > best:
            best = value
            best_branch = branch
            best_forces = forces
            best_modes = modes
            best_balls = balls
            best_lengths = lengths
            best_wins = wins
        if best > 0.75 * (1 + risk) and branch >= 9:
            break
    return (
        best_branch,
        best_forces,
        best_modes,
        best_balls,
        best_lengths,
        best_wins,
        best,
    )


class AdaptiveDynamicsAgent:
    def __init__(self, weights, params):
        self.weights = np.ascontiguousarray(weights)
        self.params = np.asarray(params, dtype=np.float64)
        self.memories = np.zeros((4, 7))
        self.tick = 0
        self.predicted = None
        self.log_likelihood = np.zeros(4)
        self.index = 0
        self.limit = 0

    def __call__(self, observation):
        obs = np.asarray(observation, dtype=np.float64)
        self.tick += 1
        previous = self.memories.copy()
        left = mirror(obs)
        if self.predicted is not None:
            # Мягкое обновление правдоподобия динамических моделей по реальному движению.
            error = np.sum((self.predicted - left[:4] * 10) ** 2, axis=1)
            if np.min(error) < 1e-5:
                self.log_likelihood = np.maximum(
                    -20, self.log_likelihood - 0.35 * np.minimum(error, 10.0)
                )
                self.log_likelihood -= np.max(self.log_likelihood)
        probability = np.exp(self.log_likelihood)
        probability /= probability.sum()
        self.predicted = np.empty((4, 4))
        for kind in range(4):
            action = physics.net(kind, left, self.memories[kind])
            self.predicted[kind] = physics.paddle_step(*tuple(left[:4] * 10), action, 1)
        if abs(obs[4]) < 1e-10 and abs(obs[5] - 1.2) < 1e-10:
            self.limit = 0
            return int(base_action(obs, self.weights, 0))
        i = self.index
        if i < self.limit:
            # Не выбираем модель соперника. Проверяем, не разошёлся ли прогноз с мячом вообще.
            valid = np.any(
                (i < self.lengths)
                & (np.max(np.abs(self.balls[:, i] - obs[4:8]), axis=1) < 0.003)
            )
            if valid:
                self.index += 1
                return int(
                    candidate_action(
                        obs, self.weights, self.branch, self.forces[i], self.modes[i]
                    )
                )
        self.branch, self.forces, self.modes, self.balls, self.lengths, wins, value = (
            plan(obs, previous, self.weights, self.params, self.tick, probability)
        )
        self.limit = (
            int(max(self.lengths))
            if value > 0.4
            else min(int(self.params[3]), int(max(self.lengths)))
        )
        self.index = 1
        return int(
            candidate_action(
                obs, self.weights, self.branch, self.forces[0], self.modes[0]
            )
        )
