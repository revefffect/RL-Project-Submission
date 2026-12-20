import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "official"))

from adaptive import AdaptiveDynamicsAgent
from policy import Agent
from volley_env import make_match
from volley_task import BUTTONS


def first_point(agent):
    match = make_match(62018201, "cem")
    game = match._game
    # После очка среда сразу заменяет мяч. Сохраняем ссылку на мяч первой подачи.
    ball = game.ball
    path = [(ball.x, ball.y)]
    hits = []
    opponent_hits = []
    bounce = ball.bounce

    def record(player):
        bounce(player)
        if player is game.agent_right:
            hits.append(len(path))
        elif player is game.agent_left:
            opponent_hits.append(len(path))

    ball.bounce = record
    for _ in range(3000):
        action = agent(match.observation())
        reward, done = match.step(BUTTONS[action])
        path.append((ball.x, ball.y))
        if reward or done:
            return np.array(path), hits, opponent_hits, reward
    raise RuntimeError("Матч не завершился за 3000 кадров")


def draw(ax, path, hits, opponent_hits, title, color):
    ax.set_xlim(-24.6, 24.6)
    ax.set_ylim(-1.9, 23)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-24, 24], [1.5, 1.5], color="slategray", lw=0.7)
    ax.vlines([-24, 24], 1.5, 15, color="lightgray", lw=0.65)
    ax.plot([0, 0], [1.5, 3.5], color="dimgray", lw=3, solid_capstyle="round")
    ax.text(0, 21, title, size=10, weight="bold", ha="center", va="center")
    ax.text(-12, -0.5, "CEM", ha="center", va="center", size=8.5, color="dimgray")
    ax.text(12, -0.5, "Агент", ha="center", va="center", size=8.5, color="dimgray")
    incoming = path[:hits[0] + 1]
    outgoing = path[hits[0]:]
    ax.plot(*incoming.T, color="gray", lw=1.05, linestyle=(0, (3, 2)))
    ax.plot(*outgoing.T, color=color, lw=1.25)
    ax.scatter(*path[hits].T, s=14, edgecolors=color, facecolors="white", lw=1.1, zorder=3)
    if opponent_hits:
        ax.scatter(
            *path[opponent_hits].T, marker="s", s=14, edgecolors=color,
            facecolors="white", lw=1.1, zorder=3
        )
    ax.scatter(*path[-1], color=color, s=18, zorder=4)
    ax.text(-0.9, 12, "Подача", ha="right", va="center", size=8.5, color="dimgray")


def main():
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = ["PT Sans", "DejaVu Sans"]
    with np.load(ROOT / "agent_weights.npz") as data:
        weights = data["weights"]
        params = data["params"]
    base = first_point(Agent(weights))
    plan = first_point(AdaptiveDynamicsAgent(weights, params))
    assert base[3] == -1 and plan[3] == 1
    assert len(base[0]) - 1 == 256 and len(plan[0]) - 1 == 198
    assert len(base[1]) == 8 and base[1][0] == 79
    assert plan[1] == [80, 93, 138]
    assert not base[2] and plan[2] == [157, 192]
    assert np.min(base[0][:, 0]) == 0
    assert np.where(plan[0][:, 0] < 0)[0][0] == 144
    print("Касания без поиска", base[1])
    print("Касания с поиском", plan[1])
    print("Касания соперника с поиском", plan[2])
    fig = plt.figure(figsize=(6.76, 1.66))
    left = fig.add_axes([0, 0, 0.483, 1])
    right = fig.add_axes([0.517, 0, 0.483, 1])
    draw(left, base[0], base[1], base[2], "Без поиска", "sienna")
    draw(right, plan[0], plan[1], plan[2], "С поиском", "teal")
    fig.savefig(ROOT / "rally.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
