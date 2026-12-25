"""Multi-armed bandits (Sutton & Barto ch. 2): greedy, epsilon-greedy, optimistic initial values and UCB.

Run ``python week2/work_on_bandits.py`` to compare the strategies on the 10-armed testbed (arm means drawn from
N(0, 1), rewards from N(mean, 1)), averaged over many independent runs.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import numpy as np


class Bandit:
    def __init__(self, mean: float = 0.0, stddev: float = 1.0, rng: np.random.Generator | None = None):
        self.__mean = mean
        self.__stddev = stddev
        self.__rng = rng if rng is not None else np.random.default_rng()

    def pullLever(self) -> float:  # noqa: N802 - name kept from the course's bandit.py
        """Simulate pulling the lever of the bandit and return the reward."""
        return float(self.__rng.normal(self.__mean, self.__stddev))


def make_testbed(k: int = 10, rng: np.random.Generator | None = None) -> tuple[list[Bandit], np.ndarray]:
    """Return ``k`` bandits with true means drawn from N(0, 1), plus those means."""
    rng = rng if rng is not None else np.random.default_rng()
    means = rng.normal(0.0, 1.0, size=k)
    return [Bandit(m, 1.0, rng) for m in means], means


def argmax_random_tiebreak(values: Sequence[float], rng: np.random.Generator) -> int:
    """Index of the maximum value, breaking ties uniformly at random (plain argmax always picks the first)."""
    best = max(values)
    ties = [i for i, v in enumerate(values) if v == best]
    return ties[0] if len(ties) == 1 else ties[int(rng.integers(len(ties)))]


def _run(bandits, iters, rng, q_init, select, alpha=None):
    """Shared loop: pick an arm with ``select(Q, N, t)``, pull it, update its estimate.

    The update is the incremental sample average, or a constant step size ``alpha`` if one is given.
    """
    Q = [float(q_init)] * len(bandits)
    N = [0] * len(bandits)
    rewards, actions = [], []
    for t in range(1, iters + 1):
        a = select(Q, N, t)
        r = bandits[a].pullLever()
        N[a] += 1
        if alpha is None:
            Q[a] += (r - Q[a]) / N[a]  # incremental sample average
        else:
            Q[a] += alpha * (r - Q[a])  # constant step size
        rewards.append(r)
        actions.append(a)
    return rewards, actions


def _epsilon_greedy_selector(epsilon, rng):
    def select(Q, N, t):
        if rng.random() < epsilon:
            return int(rng.integers(len(Q)))
        return argmax_random_tiebreak(Q, rng)

    return select


# Greedy algorithm
def run_greedy(bandits, iters=1000, rng=None, return_actions=False):
    rng = rng if rng is not None else np.random.default_rng()
    rewards, actions = _run(bandits, iters, rng, 0.0, _epsilon_greedy_selector(0.0, rng))
    return (rewards, actions) if return_actions else rewards


# epsilon-greedy algorithm
def run_epsilon_greedy(bandits, epsilon, iters=1000, rng=None, return_actions=False):
    rng = rng if rng is not None else np.random.default_rng()
    rewards, actions = _run(bandits, iters, rng, 0.0, _epsilon_greedy_selector(epsilon, rng))
    return (rewards, actions) if return_actions else rewards


# Optimistic initial values (purely greedy by default, as in Sutton & Barto fig. 2.3). Like the book this uses a
# constant step size: with a sample average the first pull of an arm would overwrite Q1 entirely, so the value of
# Q1 would make no difference.
def run_optimistic_greedy(bandits, Q1=10, epsilon=0.0, iters=1000, rng=None, return_actions=False, alpha=0.1):
    rng = rng if rng is not None else np.random.default_rng()
    rewards, actions = _run(bandits, iters, rng, Q1, _epsilon_greedy_selector(epsilon, rng), alpha)
    return (rewards, actions) if return_actions else rewards


# UCB (Upper Confidence Bound)
def run_ucb(bandits, c, iters=1000, rng=None, return_actions=False):
    rng = rng if rng is not None else np.random.default_rng()

    def select(Q, N, t):
        ucb_vals = [float("inf") if N[i] == 0 else Q[i] + c * math.sqrt(math.log(t) / N[i]) for i in range(len(Q))]
        return argmax_random_tiebreak(ucb_vals, rng)

    rewards, actions = _run(bandits, iters, rng, 0.0, select)
    return (rewards, actions) if return_actions else rewards


STRATEGIES = {
    "greedy": lambda b, n, rng: run_greedy(b, n, rng, return_actions=True),
    "eps-greedy (0.01)": lambda b, n, rng: run_epsilon_greedy(b, 0.01, n, rng, return_actions=True),
    "eps-greedy (0.1)": lambda b, n, rng: run_epsilon_greedy(b, 0.1, n, rng, return_actions=True),
    "optimistic greedy (Q1=5)": lambda b, n, rng: run_optimistic_greedy(b, 5, 0.0, n, rng, return_actions=True),
    "UCB (c=2)": lambda b, n, rng: run_ucb(b, 2, n, rng, return_actions=True),
}


def compare(runs: int = 200, iters: int = 1000, k: int = 10, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Average reward per step and % optimal action over the last half of each run, averaged over ``runs``."""
    results = {}
    for name, strategy in STRATEGIES.items():
        rng = np.random.default_rng(seed)  # same sequence of testbeds for every strategy
        avg_rewards, pct_optimal = [], []
        for _ in range(runs):
            bandits, means = make_testbed(k, rng)
            rewards, actions = strategy(bandits, iters, rng)
            half = iters // 2
            avg_rewards.append(np.mean(rewards[half:]))
            pct_optimal.append(np.mean(np.asarray(actions[half:]) == int(np.argmax(means))))
        results[name] = (float(np.mean(avg_rewards)), 100.0 * float(np.mean(pct_optimal)))
    return results


def main(argv: Sequence[str] | None = None) -> dict[str, tuple[float, float]]:
    p = argparse.ArgumentParser(description="Compare bandit strategies on the 10-armed testbed.")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    results = compare(args.runs, args.iters, seed=args.seed)
    print(f"10-armed testbed, {args.runs} runs x {args.iters} steps (seed {args.seed}); metrics over the last "
          f"{args.iters - args.iters // 2} steps")
    print(f"{'strategy':<26}{'avg reward':>12}{'% optimal':>12}")
    for name, (reward, optimal) in results.items():
        print(f"{name:<26}{reward:>12.3f}{optimal:>11.1f}%")
    return results


if __name__ == "__main__":
    main()
