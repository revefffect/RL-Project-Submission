import argparse
import multiprocessing as mp

from run import HOLDOUT_SEEDS, OPPONENTS, ROOT, compare
from policy import initial_weights

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with np.load(ROOT / "agent_weights.npz") as checkpoint:
        trained = checkpoint["weights"]
        params = checkpoint["params"]

    baseline = initial_weights()
    variants = [
        ("GA", baseline, "network"),
        ("GA + CEM", trained, "network"),
        ("GA + search", baseline, "planner"),
        ("GA + CEM + search", trained, "planner"),
    ]
    frames = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for name, weights, mode in variants:
            print(name, flush=True)
            frame = compare(pool, weights, params, HOLDOUT_SEEDS, mode)
            frame["model"] = name
            frames.append(frame)

    matches = pd.concat(frames, ignore_index=True)
    matches.to_csv(ROOT / "ablation_scores.csv", index=False)
    scores = matches.pivot_table(index="opponent_id", columns="model", values="score")
    scores = scores.loc[list(OPPONENTS), [name for name, _, _ in variants]]
    scores.loc["Mean"] = scores.mean()
    print(scores.to_string(float_format="{:.3f}".format))
    print(matches.groupby("model", sort=False).ticks.agg(["mean", "max"]))


if __name__ == "__main__":
    main()
