import argparse
import hashlib
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "official"))
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

import volley_task
from adaptive import AdaptiveDynamicsAgent
from policy import Agent, initial_weights

OPPONENTS = ("original", "cem", "ppo", "ga")
TUNING_SEEDS = tuple(range(62018100, 62018124))
HOLDOUT_SEEDS = tuple(range(62018200, 62018240))
CANDIDATES = ((300, 80, 0.02, 45), (350, 128, 0.01, 45), (400, 168, 0.01, 55))


def play(job):
    weights, params, seed, opponent, mode = job
    if mode == "network":
        agent = Agent(weights)
    else:
        agent = AdaptiveDynamicsAgent(weights, params)
    # Seed и имя соперника нужны только официальной среде.
    return volley_task.rollout(int(seed), agent, opponent)


def replay(job):
    seed, opponent, trace = job
    return volley_task.replay(int(seed), trace, opponent)


def evaluate(pool, jobs, progress=False):
    results = []
    for result in pool.imap(play, jobs, chunksize=1):
        results.append(result)
        if progress and len(results) % 100 == 0:
            print(f"Матчей: {len(results)}", flush=True)
    return results


def compare(pool, weights, params, seeds, label):
    frame = pd.DataFrame(
        [(seed, opponent) for seed in seeds for opponent in OPPONENTS],
        columns=["seed", "opponent_id"],
    )
    jobs = [
        (weights, params, row.seed, row.opponent_id, label)
        for row in frame.itertuples()
    ]
    results = evaluate(pool, jobs)
    frame["score"] = [score for _, score in results]
    frame["ticks"] = [len(trace) - 1 for trace, _ in results]
    print(frame.groupby("opponent_id").score.mean().to_string(), flush=True)
    print("Среднее:", frame.score.mean(), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("tune", "holdout", "submit", "verify"), default="submit"
    )
    parser.add_argument(
        "--candidate", type=int, choices=range(len(CANDIDATES)), default=None
    )
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "agent_weights.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()
    episodes = pd.read_csv(ROOT / "official" / "episodes.csv", dtype={"id": str})
    assert len(episodes) == 1000 and episodes.id.is_unique
    assert episodes.groupby("opponent_id").size().to_dict() == dict.fromkeys(
        OPPONENTS, 250
    )
    assert not set(TUNING_SEEDS + HOLDOUT_SEEDS).intersection(episodes.seed)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        if args.mode == "tune":
            arrays = np.load(ROOT / "weights.npz", allow_pickle=False)
            weights = arrays["weights"]
            results = []
            for params in CANDIDATES:
                print("Параметры:", params, flush=True)
                frame = compare(pool, weights, params, TUNING_SEEDS, "planner")
                frame["candidate"] = len(results)
                results.append(frame)
            summary = pd.concat(results, ignore_index=True)
            summary.to_csv(ROOT / "tuning_scores.csv", index=False)
            means = summary.groupby("candidate").score.mean()
            best = int(means.idxmax()) if args.candidate is None else args.candidate
            assert (
                means[best] == means.max()
            ), "Кандидат не достиг лучшего результата настройки"
            np.savez(args.checkpoint, weights=weights, params=CANDIDATES[best])
            print("Выбраны параметры:", CANDIDATES[best], flush=True)
            return
        arrays = np.load(args.checkpoint, allow_pickle=False)
        weights, params = arrays["weights"], arrays["params"]
        if args.mode == "holdout":
            frames = []
            for label, model, method in (
                ("baseline", initial_weights(), "network"),
                ("trained", weights, "network"),
                ("planner", weights, "planner"),
            ):
                print(label, flush=True)
                frame = compare(pool, model, params, HOLDOUT_SEEDS, method)
                frame["model"] = label
                frames.append(frame)
            pd.concat(frames, ignore_index=True).to_csv(
                ROOT / "holdout_scores.csv", index=False
            )
            return
        if args.mode == "submit":
            jobs = [
                (weights, params, row.seed, row.opponent_id, "planner")
                for row in episodes.itertuples()
            ]
            results = evaluate(pool, jobs, progress=True)
            submission = pd.DataFrame(
                {"id": episodes.id, "actions": [trace for trace, _ in results]}
            )
            expected_scores = [score for _, score in results]
            submission.to_csv(args.output, index=False, lineterminator="\n")
        else:
            expected_scores = None
        saved = pd.read_csv(args.output, dtype=str, keep_default_na=False)
        assert saved.columns.to_list() == ["id", "actions"]
        assert saved.id.to_list() == episodes.id.to_list()
        assert saved.actions.str.fullmatch(r"a[0-5]{1,3000}").all()
        jobs = [
            (row.seed, row.opponent_id, trace)
            for row, trace in zip(episodes.itertuples(), saved.actions)
        ]
        replayed = pool.map(replay, jobs, chunksize=4)
        if expected_scores is not None:
            assert replayed == expected_scores
        episodes["score"] = replayed
        score_path = args.output.with_name(args.output.stem + "_scores.csv")
        episodes.to_csv(score_path, index=False)
        summary = episodes.groupby("opponent_id").score.agg(
            ["mean", "min", "max", "size"]
        )
        print(summary.to_string(), flush=True)
        print("Среднее:", summary["mean"].mean(), flush=True)
        print("Матчей ниже 5:", sum(episodes.score < 5), flush=True)
        print(
            "SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest(), flush=True
        )


if __name__ == "__main__":
    main()
