"""Ускоренная физика volley_env.Match для обучения и прогноза.

Семантика повторяет official/volley_env.py, включая замороженные политики
соперников из opponent_policies.py, задержку подачи 30 кадров и устаревание
наблюдения на один тик после разыгранного очка. Подачи считаются заранее в
Python, поскольку seeding MT19937 внутри numba недоступен.
"""

import math

import numpy as np
from numba import njit

import opponent_policies as op

GRAVITY = -9.8 * 2 * 1.5
TIMESTEP = 1 / 30.0
NUDGE = 0.1
REF_W = 48.0
REF_H = 48.0
REF_U = 1.5
REF_WALL_WIDTH = 1.0
REF_WALL_HEIGHT = 3.5
PLAYER_SPEED_X = 17.5
PLAYER_SPEED_Y = 13.5
MAX_BALL_SPEED = 22.5
MAX_STEPS = 3000

GA0 = np.ascontiguousarray(op.GA_WEIGHT_0, dtype=np.float64)
GA1 = np.ascontiguousarray(op.GA_WEIGHT_1, dtype=np.float64)
GA2 = np.ascontiguousarray(op.GA_WEIGHT_2, dtype=np.float64)
GB0 = np.ascontiguousarray(op.GA_BIAS_0, dtype=np.float64)
GB1 = np.ascontiguousarray(op.GA_BIAS_1, dtype=np.float64)
GB2 = np.ascontiguousarray(op.GA_BIAS_2, dtype=np.float64)
PP0 = np.ascontiguousarray(op.PPO_WEIGHT_0, dtype=np.float64)
PP1 = np.ascontiguousarray(op.PPO_WEIGHT_1, dtype=np.float64)
PP2 = np.ascontiguousarray(op.PPO_WEIGHT_2, dtype=np.float64)
PB0 = np.ascontiguousarray(op.PPO_BIAS_0, dtype=np.float64)
PB1 = np.ascontiguousarray(op.PPO_BIAS_1, dtype=np.float64)
PB2 = np.ascontiguousarray(op.PPO_BIAS_2, dtype=np.float64)
RW = np.ascontiguousarray(
    np.stack([op.BaselinePolicy().weight, op.CEM_WEIGHT]), dtype=np.float64
)
RB = np.ascontiguousarray(
    np.stack([op.BaselinePolicy().bias, op.CEM_BIAS]), dtype=np.float64
)


@njit(cache=True, inline="always")
def action_id(toward, away, jump):
    return int(toward and not away) + 2 * int(away and not toward) + 3 * int(jump)


@njit(cache=True)
def net(kind, obs, mem):
    """Действие соперника по наблюдению. Память рекуррентной модели обновляется на месте."""
    if kind == 3:
        z = np.tanh(obs @ GA0 + GB0)
        z = np.tanh(z @ GA1 + GB1)
        z = z @ GA2 + GB2
        return action_id(z[0] > 0, z[1] > 0, z[2] > 0)
    if kind == 2:
        x = obs.astype(np.float32).astype(np.float64)
        z = np.tanh(x @ PP0 + PB0)
        z = np.tanh(z @ PP1 + PB1)
        z = z @ PP2 + PB2
        return action_id(z[0] > 0, z[1] > 0, z[2] > 0)
    x_full = np.empty(15)
    x_full[:8] = obs[:8]
    x_full[8:] = mem
    mem[:] = np.tanh(RW[kind] @ x_full + RB[kind])
    return action_id(mem[0] > 0.75, mem[1] > 0.75, mem[2] > 0.75)


@njit(cache=True)
def observation(mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, left):
    """Наблюдение игрока в координатах его стороны, делённое на 10."""
    out = np.empty(12)
    if not left:
        out[0] = mx / 10.0
        out[1] = my / 10.0
        out[2] = mvx / 10.0
        out[3] = mvy / 10.0
        out[4] = bx / 10.0
        out[5] = by / 10.0
        out[6] = bvx / 10.0
        out[7] = bvy / 10.0
        out[8] = -lx / 10.0
        out[9] = ly / 10.0
        out[10] = -lvx / 10.0
        out[11] = lvy / 10.0
    else:
        out[0] = -lx / 10.0
        out[1] = ly / 10.0
        out[2] = -lvx / 10.0
        out[3] = lvy / 10.0
        out[4] = -bx / 10.0
        out[5] = by / 10.0
        out[6] = -bvx / 10.0
        out[7] = bvy / 10.0
        out[8] = mx / 10.0
        out[9] = my / 10.0
        out[10] = mvx / 10.0
        out[11] = mvy / 10.0
    return out


@njit(cache=True, inline="always")
def paddle_step(x, y, vx, vy, action, direction):
    dvx = 0.0
    dvy = 0.0
    if action % 3 == 1:
        dvx = -PLAYER_SPEED_X
    elif action % 3 == 2:
        dvx = PLAYER_SPEED_X
    if action >= 3:
        dvy = PLAYER_SPEED_Y
    vy = vy + GRAVITY * TIMESTEP
    if y <= REF_U + NUDGE * TIMESTEP:
        vy = dvy
    vx = dvx * direction
    x = x + vx * TIMESTEP
    y = y + vy * TIMESTEP
    if y <= REF_U:
        y = REF_U
        vy = 0.0
    if x * direction <= REF_WALL_WIDTH / 2 + 1.5:
        vx = 0.0
        x = direction * (REF_WALL_WIDTH / 2 + 1.5)
    if x * direction >= REF_W / 2 - 1.5:
        vx = 0.0
        x = direction * (REF_W / 2 - 1.5)
    return x, y, vx, vy


@njit(cache=True, inline="always")
def ball_bounce(bx, by, bvx, bvy, px, py, pvx, pvy, radius):
    ddx = bx - px
    ddy = by - py
    dist2 = ddx * ddx + ddy * ddy
    if radius * radius > dist2:
        dist = math.sqrt(dist2)
        nx = ddx / dist
        ny = ddy / dist
        ux = bvx - pvx
        uy = bvy - pvy
        un = ux * nx + uy * ny
        bvx = ux - nx * (un * 2.0) + pvx
        bvy = uy - ny * (un * 2.0) + pvy
        while (bx - px) * (bx - px) + (by - py) * (by - py) < radius * radius:
            bx += nx * NUDGE
            by += ny * NUDGE
        return bx, by, bvx, bvy
    return bx, by, bvx, bvy


@njit(cache=True)
def step(
    mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, delay, action, opp_action
):
    """Один кадр физики. Возвращает новое состояние и счёт очка."""
    lx, ly, lvx, lvy = paddle_step(lx, ly, lvx, lvy, opp_action, -1)
    mx, my, mvx, mvy = paddle_step(mx, my, mvx, mvy, action, 1)
    if delay == 0:
        bpx = bx
        bvy = bvy + GRAVITY * TIMESTEP
        speed2 = bvx * bvx + bvy * bvy
        if speed2 > MAX_BALL_SPEED * MAX_BALL_SPEED:
            mag = math.sqrt(speed2)
            bvx = bvx / mag * MAX_BALL_SPEED
            bvy = bvy / mag * MAX_BALL_SPEED
        bx = bx + bvx * TIMESTEP
        by = by + bvy * TIMESTEP
    else:
        delay = delay - 1
    bx, by, bvx, bvy = ball_bounce(bx, by, bvx, bvy, lx, ly, lvx, lvy, 2.0)
    bx, by, bvx, bvy = ball_bounce(bx, by, bvx, bvy, mx, my, mvx, mvy, 2.0)
    bx, by, bvx, bvy = ball_bounce(
        bx, by, bvx, bvy, 0.0, REF_WALL_HEIGHT, 0.0, 0.0, 1.0
    )

    reward = 0
    if bx <= 0.5 - REF_W / 2:
        bvx = -bvx
        bx = 0.5 - REF_W / 2 + NUDGE * TIMESTEP
    if bx >= REF_W / 2 - 0.5:
        bvx = -bvx
        bx = REF_W / 2 - 0.5 - NUDGE * TIMESTEP
    if by <= 0.5 + REF_U:
        bvy = -bvy
        by = 0.5 + REF_U + NUDGE * TIMESTEP
        reward = 1 if bx <= 0.0 else -1
        return mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, delay, reward
    if by >= REF_H - 0.5:
        bvy = -bvy
        by = REF_H - 0.5 - NUDGE * TIMESTEP
    if (
        bx <= REF_WALL_WIDTH / 2 + 0.5
        and bpx > REF_WALL_WIDTH / 2 + 0.5
        and by <= REF_WALL_HEIGHT
    ):
        bvx = -bvx
        bx = REF_WALL_WIDTH / 2 + 0.5 + NUDGE * TIMESTEP
    if (
        bx >= -REF_WALL_WIDTH / 2 - 0.5
        and bpx < -REF_WALL_WIDTH / 2 - 0.5
        and by <= REF_WALL_HEIGHT
    ):
        bvx = -bvx
        bx = -REF_WALL_WIDTH / 2 - 0.5 - NUDGE * TIMESTEP
    return mx, my, mvx, mvy, lx, ly, lvx, lvy, bx, by, bvx, bvy, bpx, delay, reward


def gym_rng(seed):
    import hashlib
    import operator

    seed = operator.index(seed)
    normalized = str(seed % (1 << 64)).encode("ascii")
    digest = hashlib.sha512(normalized).digest()[:8]
    low = int.from_bytes(digest[:4], "little")
    high = int.from_bytes(digest[4:], "little")
    words = [low, high] if high else [low]
    return np.random.RandomState(words)


def serve_uniform(rng, low, high):
    numerator, denominator = rng.random_sample().as_integer_ratio()
    return (low * denominator + (high - low) * numerator) / denominator


def serves_for(seed, count=16):
    rng = gym_rng(seed)
    out = np.empty((count, 2))
    for i in range(count):
        out[i, 0] = serve_uniform(rng, -20, 20)
        out[i, 1] = serve_uniform(rng, 10, 25)
    return out
