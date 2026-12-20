import numpy as np
from numba import njit

import physics
from policy import action


@njit(cache=True)
def mirror(obs):
    out = obs.copy()
    out[:4] = obs[8:12]
    out[8:12] = obs[:4]
    out[4] = -obs[4]
    out[6] = -obs[6]
    return out


@njit(cache=True)
def base_action(obs, weights, base):
    if base == 0:
        return action(obs, weights)
    return physics.net(2, obs, np.zeros(7))
