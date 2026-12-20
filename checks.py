import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "official"))

import numpy as np
import pandas as pd

import physics
import volley_task
from adaptive import AdaptiveDynamicsAgent
from policy import Agent
from train import match_score


def main():
    arrays = np.load(ROOT / "agent_weights.npz", allow_pickle=False)
    weights, params = arrays["weights"], arrays["params"]
    names = ("original", "cem", "ppo", "ga")
    episodes = pd.read_csv(ROOT / "official" / "episodes.csv")
    seeds = range(62018300, 62018304)
    assert not set(seeds).intersection(episodes.seed)
    for seed in seeds:
        for kind, opponent in enumerate(names):
            _, official = volley_task.rollout(seed, Agent(weights), opponent)
            accelerated = match_score(weights, kind, physics.serves_for(seed, 12))
            assert official == accelerated
    print("Разность очков совпала в 16 тестовых матчах.")
    for opponent in names:
        first = AdaptiveDynamicsAgent(weights, params)
        second = AdaptiveDynamicsAgent(weights, params)
        trace_1, score_1 = volley_task.rollout(62018304, first, opponent)
        trace_2, score_2 = volley_task.rollout(62018304, second, opponent)
        assert trace_1 == trace_2 and score_1 == score_2
    print("Детерминированность и сброс памяти проверены на четырёх матчах.")


if __name__ == "__main__":
    main()
