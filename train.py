import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "official"))

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from numba import njit, prange

import physics
from policy import action, initial_weights


@njit(cache=True)
def match_score(weights, kind, serves):
    mx, my, mvx, mvy = 12.0, 1.5, 0.0, 0.0
    lx, ly, lvx, lvy = -12.0, 1.5, 0.0, 0.0
    bx, by, bvx, bvy = 0.0, 12.0, serves[1, 0], serves[1, 1]
    bpx = bx
    delay = 30
    mem = np.zeros(7)
    student = physics.observation(
        mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, False
    )
    opponent = physics.observation(
        mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, True
    )
    won = 0
    lost = 0
    for _ in range(3000):
        a = action(student, weights)
        b = physics.net(kind, opponent, mem)
        mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, delay, reward = (
            physics.step(
                mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, delay, a, b
            )
        )
        if reward:
            won += int(reward > 0)
            lost += int(reward < 0)
            if won == 5 or lost == 5:
                break
            bx, by = 0.0, 12.0
            bvx, bvy = serves[won + lost + 1]
            bpx, delay = bx, 30
        else:
            student = physics.observation(
                mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, False
            )
            opponent = physics.observation(
                mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, True
            )
    return won - lost


@njit(cache=True, parallel=True)
def evaluate(candidates, serves):
    # Все кандидаты играют на одинаковых стартах против всех соперников.
    result = np.empty((len(candidates), len(serves), 4))
    for i in prange(len(candidates) * len(serves) * 4):
        c = i // (len(serves) * 4)
        s = i // 4 % len(serves)
        k = i % 4
        result[c, s, k] = match_score(candidates[c], k, serves[s])
    return result


def make_serves(seeds):
    return np.stack([physics.serves_for(seed, 12) for seed in seeds])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--output", type=Path, default=ROOT / "weights.npz")
    args = parser.parse_args()
    rng = np.random.default_rng(20261220)
    official = set(
        pd.read_csv(Path(__file__).parent / "official" / "episodes.csv").seed
    )
    train_seeds = list(range(62012000, 62012040))
    valid_seeds = list(range(62013000, 62013024))
    assert not official.intersection(train_seeds + valid_seeds)
    serves = make_serves(train_seeds)
    valid = make_serves(valid_seeds)
    mean = initial_weights()
    best = mean.copy()
    best_score = float(evaluate(best[None], valid).mean())
    print("Initial validation:", best_score, flush=True)
    history = []
    for step in range(args.rounds):
        n = len(train_seeds)
        start = (step * 5) % n
        indices = [(start + i) % n for i in range(8)]
        sigma = max(0.026, 0.23 * 0.92**step)
        candidates = mean + rng.normal(0, sigma, size=(args.population, *mean.shape))
        candidates[0] = mean
        candidates[1] = best
        result = evaluate(candidates, serves[indices])
        scores = result.mean(axis=(1, 2))
        order = np.argsort(scores)[::-1]
        mean = candidates[order[: max(3, args.population // 8)]].mean(axis=0)
        finalists = np.stack([best, mean, candidates[order[0]], candidates[order[1]]])
        valid_result = evaluate(finalists, valid)
        valid_scores = valid_result.mean(axis=(1, 2))
        selected = int(np.argmax(valid_scores))
        best = finalists[selected].copy()
        best_score = float(valid_scores[selected])
        print(
            step + 1,
            "train",
            float(scores[order[0]]),
            "validation",
            best_score,
            valid_result[selected].mean(axis=0),
            flush=True,
        )
        history.append([step + 1, float(scores[order[0]]), best_score])
        np.savez(
            args.output,
            weights=best,
            history=np.array(history),
            train_seeds=train_seeds,
            validation_seeds=valid_seeds,
        )


if __name__ == "__main__":
    main()
