import numpy as np
from numba import njit

import physics


@njit(cache=True)
def features(obs):
    hidden = np.tanh(obs @ physics.GA0 + physics.GB0)
    hidden = np.tanh(hidden @ physics.GA1 + physics.GB1)
    result = np.empty(23)
    result[:10] = hidden
    result[10:22] = obs
    result[22] = 1.0
    return result


@njit(cache=True)
def action(obs, weights):
    logits = features(obs) @ weights
    return physics.action_id(logits[0] > 0, logits[1] > 0, logits[2] > 0)


class Agent:
    def __init__(self, weights):
        self.weights = np.ascontiguousarray(weights)

    def __call__(self, observation):
        obs = np.asarray(observation, dtype=np.float64)
        return int(action(obs, self.weights))


def initial_weights():
    weights = np.zeros((23, 3))
    weights[:10] = physics.GA2
    weights[22] = physics.GB2
    return weights
