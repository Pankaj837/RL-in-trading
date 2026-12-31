"""Why is the agent out of the market so often? The same agent on random prices, with two kinds of step size.

The prices are random walks with an upward drift, so there is nothing to time and holding the share is the best policy.
``constant`` is the project's step size of 0.1, ``decaying`` is 1 / N^0.8 with N the number of updates of that entry of
the Q-table. No data is downloaded. Usage::

    python week4/step_size_check.py         # about a minute, writes step_size_check.json
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from final_project import TradingEnv, epsilon_greedy, q_update, run_greedy_policy, train
from walk_forward import CachedFeatures, exposure

OUT = Path(__file__).resolve().parent / "step_size_check.json"
DRIFT, VOLATILITY = 0.0008, 0.015  # per day
TRAIN_DAYS, TEST_DAYS = 1008, 252
SERIES = 16


def train_decaying(prices: np.ndarray, encoder, seed: int, episodes: int = 200) -> np.ndarray:
    """``final_project.train`` with the step size 1 / N^0.8 instead of a constant."""
    rng = np.random.default_rng(seed)
    env = TradingEnv(prices, start=encoder.warmup)
    Q = np.zeros((encoder.n_states, 3))
    N = np.zeros_like(Q)
    for _ in range(episodes):
        env.reset()
        s = encoder.encode(env.prices, env.t, env.stock)
        while not env.done:
            a = epsilon_greedy(Q[s], 0.1, rng)
            t_next, r, done = env.step(a)
            s_next = encoder.encode(env.prices, t_next, env.stock)
            N[s, a] += 1
            q_update(Q, s, a, r, s_next, done, N[s, a] ** -0.8, 0.95)
            s = s_next
    return Q


def one_series(seed: int, episodes: int = 200) -> dict:
    returns = np.random.default_rng(seed).normal(DRIFT, VOLATILITY, TRAIN_DAYS + TEST_DAYS)
    prices = 100 * np.exp(np.cumsum(returns))
    past, test = prices[:TRAIN_DAYS], prices[TRAIN_DAYS:]
    row = {"series": seed, "buy_and_hold": round(100 * (test[-1] / test[0] - 1), 2)}
    for name, learn in (("constant", train), ("decaying", train_decaying)):
        q = learn(past, CachedFeatures(past), seed=seed, episodes=episodes)
        result = run_greedy_policy(prices, CachedFeatures(prices), q, start=TRAIN_DAYS)
        row[name] = {"exposure": round(exposure(result.values, test), 3),
                     "agent": round(100 * (result.final_value - 10_000) / test[0], 2)}
    return row


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(one_series, range(1, SERIES + 1)))
    summary = {"buy_and_hold": round(float(np.mean([r["buy_and_hold"] for r in rows])), 1)}
    for name in ("constant", "decaying"):
        summary[name] = {k: round(float(np.mean([r[name][k] for r in rows])), 3) for k in ("exposure", "agent")}
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
