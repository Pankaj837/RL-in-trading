"""Tabular Q-learning trading agent benchmarked against buy-and-hold (WiDS final project).

The agent trades a single share of one stock using daily closing prices:

* actions: 0 = Hold, 1 = Buy (only when flat), 2 = Sell (only when holding)
* an action chosen on day ``t`` is executed at the day-``t`` close, then the environment moves to day ``t + 1``
* reward: change in portfolio value (cash + share value) from day ``t`` to day ``t + 1``

Two state representations are available:

* ``time`` (default, the original project setup): the state is the trading-day index plus the holding flag. The
  Q-table effectively memorises what to do on each calendar day, so it can only be evaluated in-sample.
* ``features``: a small, date-free state built only from past prices (5-day momentum bucket, price above or below its
  20-day moving average) plus the holding flag. It generalises to unseen dates, so it supports an out-of-sample test
  period via ``--split-date``.

Examples::

    python week4/final_project.py                                   # original setup: AAPL 2018-2022, in-sample
    python week4/final_project.py --state features --split-date 2022-01-01 --seed 0
    python week4/final_project.py --ticker MSFT --episodes 500 --plot equity.png
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

HOLD, BUY, SELL = 0, 1, 2
ACTIONS = ("Hold", "Buy", "Sell")
N_ACTIONS = len(ACTIONS)


# --------------------------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------------------------
def load_prices(ticker: str, start: str, end: str):
    """Download daily closes (split/dividend adjusted) with yfinance and return them as a pandas Series.

    ``end`` is exclusive, as in ``yfinance.download``.
    """
    import pandas as pd
    import yfinance as yf

    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise RuntimeError(f"No price data returned for {ticker} between {start} and {end}")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns (field, ticker) MultiIndex columns
        close = close.iloc[:, 0]
    return close.dropna().astype(float)


# --------------------------------------------------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------------------------------------------------
class TradingEnv:
    """Long-only, single-share trading environment over a price series.

    ``start`` lets an episode begin part-way through ``prices`` so that earlier prices can serve as history for
    feature-based states without being traded on.
    """

    def __init__(self, prices: Sequence[float], initial_cash: float = 10_000.0, start: int = 0):
        self.prices = np.asarray(prices, dtype=float).ravel()
        if start < 0 or len(self.prices) - start < 2:
            raise ValueError("need at least two prices from `start` onwards")
        self.initial_cash = float(initial_cash)
        self.start = start
        self.reset()

    def reset(self) -> int:
        self.t = self.start
        self.cash = self.initial_cash
        self.stock = 0
        self.n_trades = 0
        self.done = False
        return self.t

    def portfolio_value(self) -> float:
        return self.cash + self.stock * self.prices[self.t]

    def step(self, action: int) -> tuple[int, float, bool]:
        """Apply ``action`` at today's close, advance one day and return ``(t, reward, done)``."""
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        if action not in (HOLD, BUY, SELL):
            raise ValueError(f"invalid action {action!r}")

        price = self.prices[self.t]
        value_before = self.cash + self.stock * price

        if action == BUY and self.stock == 0 and self.cash >= price:
            self.cash -= price
            self.stock = 1
            self.n_trades += 1
        elif action == SELL and self.stock == 1:
            self.cash += price
            self.stock = 0
            self.n_trades += 1

        self.t += 1
        reward = self.portfolio_value() - value_before
        self.done = self.t >= len(self.prices) - 1
        return self.t, reward, self.done


# --------------------------------------------------------------------------------------------------------------------
# State encoders
# --------------------------------------------------------------------------------------------------------------------
class TimeIndexState:
    """State = (trading-day index, holding flag). Only meaningful in-sample."""

    name = "time"
    warmup = 0

    def __init__(self, n_prices: int):
        self.n_states = 2 * n_prices

    def encode(self, prices: np.ndarray, t: int, stock: int) -> int:
        return 2 * t + stock


class MarketFeatureState:
    """State built from past prices only: momentum bucket x trend flag x holding flag.

    * momentum: ``prices[t] / prices[t - momentum_window] - 1`` bucketed by ``edges``
    * trend: whether ``prices[t]`` is above the mean of the last ``trend_window`` prices (including ``t``)
    """

    name = "features"

    def __init__(self, momentum_window: int = 5, trend_window: int = 20,
                 edges: Sequence[float] = (-0.02, -0.005, 0.005, 0.02)):
        self.momentum_window = momentum_window
        self.trend_window = trend_window
        self.edges = np.asarray(edges, dtype=float)
        self.warmup = max(momentum_window, trend_window - 1)
        self.n_states = (len(self.edges) + 1) * 2 * 2

    def encode(self, prices: np.ndarray, t: int, stock: int) -> int:
        if t < self.warmup:
            raise ValueError(f"t={t} is inside the {self.warmup}-day warm-up window")
        momentum = prices[t] / prices[t - self.momentum_window] - 1.0
        momentum_bin = int(np.searchsorted(self.edges, momentum, side="right"))
        trend = int(prices[t] > prices[t - self.trend_window + 1: t + 1].mean())
        return (momentum_bin * 2 + trend) * 2 + stock


# --------------------------------------------------------------------------------------------------------------------
# Q-learning
# --------------------------------------------------------------------------------------------------------------------
def q_update(Q: np.ndarray, s: int, a: int, r: float, s_next: int, done: bool, alpha: float, gamma: float) -> None:
    """One tabular Q-learning (Bellman) update; terminal transitions do not bootstrap."""
    target = r if done else r + gamma * Q[s_next].max()
    Q[s, a] += alpha * (target - Q[s, a])


def epsilon_greedy(q_row: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    return int(np.argmax(q_row))


def train(prices: Sequence[float], encoder, episodes: int = 200, alpha: float = 0.1, gamma: float = 0.95,
          epsilon: float = 0.1, initial_cash: float = 10_000.0, seed: int | None = 42) -> np.ndarray:
    """Train a Q-table on ``prices`` and return it (shape ``(encoder.n_states, 3)``)."""
    rng = np.random.default_rng(seed)
    env = TradingEnv(prices, initial_cash=initial_cash, start=encoder.warmup)
    Q = np.zeros((encoder.n_states, N_ACTIONS))
    for _ in range(episodes):
        env.reset()
        s = encoder.encode(env.prices, env.t, env.stock)
        while not env.done:
            a = epsilon_greedy(Q[s], epsilon, rng)
            t_next, r, done = env.step(a)
            s_next = encoder.encode(env.prices, t_next, env.stock)
            q_update(Q, s, a, r, s_next, done, alpha, gamma)
            s = s_next
    return Q


@dataclass
class EpisodeResult:
    final_value: float
    n_trades: int
    values: np.ndarray  # portfolio value on every day of the episode, starting with the initial cash


def run_greedy_policy(prices: Sequence[float], encoder, Q: np.ndarray, initial_cash: float = 10_000.0,
                      start: int | None = None) -> EpisodeResult:
    """Run the learned policy without exploration."""
    env = TradingEnv(prices, initial_cash=initial_cash, start=encoder.warmup if start is None else start)
    env.reset()
    values = [env.portfolio_value()]
    while not env.done:
        s = encoder.encode(env.prices, env.t, env.stock)
        env.step(int(np.argmax(Q[s])))
        values.append(env.portfolio_value())
    return EpisodeResult(env.portfolio_value(), env.n_trades, np.asarray(values))


def buy_and_hold(prices: Sequence[float], initial_cash: float = 10_000.0, start: int = 0) -> EpisodeResult:
    """Buy one share at ``prices[start]`` and hold it to the last price."""
    p = np.asarray(prices, dtype=float).ravel()
    if initial_cash < p[start]:
        raise ValueError(f"initial cash {initial_cash:g} does not cover one share at {p[start]:g}")
    values = initial_cash - p[start] + p[start:]
    return EpisodeResult(float(values[-1]), 1, values)


# --------------------------------------------------------------------------------------------------------------------
# Experiment / CLI
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class PeriodReport:
    label: str
    first_date: str
    last_date: str
    agent: EpisodeResult
    baseline: EpisodeResult


def make_encoder(state: str, n_prices: int):
    if state == "time":
        return TimeIndexState(n_prices)
    if state == "features":
        return MarketFeatureState()
    raise ValueError(f"unknown state representation {state!r}")


def run_experiment(prices, state: str = "time", split_date: str | None = None, episodes: int = 200,
                   alpha: float = 0.1, gamma: float = 0.95, epsilon: float = 0.1, initial_cash: float = 10_000.0,
                   seed: int | None = 42) -> list[PeriodReport]:
    """Train on ``prices`` (a date-indexed pandas Series) and evaluate.

    Without ``split_date`` the agent is trained and evaluated on the same period (the original project setup). With
    ``split_date`` it is trained on prices strictly before that date and evaluated on prices from that date on; the
    test period may use pre-split prices only as feature history.
    """
    import pandas as pd

    dates = pd.DatetimeIndex(prices.index)
    values = prices.to_numpy(dtype=float)

    if split_date is None:
        encoder = make_encoder(state, len(values))
        Q = train(values, encoder, episodes, alpha, gamma, epsilon, initial_cash, seed)
        start = encoder.warmup
        return [PeriodReport("in-sample (train = test)", str(dates[start].date()), str(dates[-1].date()),
                             run_greedy_policy(values, encoder, Q, initial_cash),
                             buy_and_hold(values, initial_cash, start))]

    if state == "time":
        raise ValueError("the time-index state cannot generalise to unseen dates; use --state features with "
                         "--split-date")
    split = int(dates.searchsorted(pd.Timestamp(split_date)))
    encoder = make_encoder(state, len(values))
    if split <= encoder.warmup + 1 or split >= len(values) - 1:
        raise ValueError(f"split date {split_date} leaves too little data on one side")

    train_prices = values[:split]
    Q = train(train_prices, encoder, episodes, alpha, gamma, epsilon, initial_cash, seed)
    train_start = encoder.warmup
    return [
        PeriodReport("train", str(dates[train_start].date()), str(dates[split - 1].date()),
                     run_greedy_policy(train_prices, encoder, Q, initial_cash),
                     buy_and_hold(train_prices, initial_cash, train_start)),
        PeriodReport("test (out-of-sample)", str(dates[split].date()), str(dates[-1].date()),
                     run_greedy_policy(values, encoder, Q, initial_cash, start=split),
                     buy_and_hold(values, initial_cash, split)),
    ]


def format_report(reports: list[PeriodReport], initial_cash: float) -> str:
    lines = []
    for rep in reports:
        lines.append(f"[{rep.label}] {rep.first_date} -> {rep.last_date} ({len(rep.agent.values)} trading days)")
        for name, res in (("RL agent", rep.agent), ("Buy-and-hold", rep.baseline)):
            pnl = res.final_value - initial_cash
            lines.append(f"  {name:<13} final portfolio value: {res.final_value:,.2f}  (P&L {pnl:+,.2f}, "
                         f"{res.n_trades} trade{'' if res.n_trades == 1 else 's'})")
    return "\n".join(lines)


def plot_reports(reports: list[PeriodReport], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(reports), figsize=(7 * len(reports), 4), squeeze=False)
    for ax, rep in zip(axes[0], reports, strict=True):
        ax.plot(rep.agent.values, label="RL agent")
        ax.plot(rep.baseline.values, label="Buy-and-hold")
        ax.set_title(f"{rep.label}: {rep.first_date} to {rep.last_date}")
        ax.set_xlabel("trading day")
        ax.set_ylabel("portfolio value")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2018-01-01", help="first date to download (inclusive)")
    p.add_argument("--end", default="2023-01-01", help="last date to download (exclusive)")
    p.add_argument("--split-date", default=None,
                   help="train before this date, test from it on (requires --state features)")
    p.add_argument("--state", choices=("time", "features"), default="time",
                   help="state representation (default: time, the original setup)")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.1, help="learning rate")
    p.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    p.add_argument("--epsilon", type=float, default=0.1, help="exploration rate during training")
    p.add_argument("--initial-cash", type=float, default=10_000.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot", metavar="PNG", default=None, help="save equity curves to this file")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None, price_loader: Callable = load_prices) -> list[PeriodReport]:
    args = parse_args(argv)
    if args.split_date is not None and args.state == "time":
        raise SystemExit("--split-date needs --state features (a time-indexed Q-table cannot be used on new dates)")

    prices = price_loader(args.ticker, args.start, args.end)
    print(f"{args.ticker}: {len(prices)} trading days ({prices.index[0].date()} -> {prices.index[-1].date()})")
    reports = run_experiment(prices, args.state, args.split_date, args.episodes, args.alpha, args.gamma,
                             args.epsilon, args.initial_cash, args.seed)
    print(f"state={args.state}  episodes={args.episodes}  alpha={args.alpha}  gamma={args.gamma}  "
          f"epsilon={args.epsilon}  seed={args.seed}")
    if args.split_date is None:
        print("Note: in-sample evaluation - the agent is evaluated on the same prices it was trained on.")
    print(format_report(reports, args.initial_cash))
    if args.plot:
        plot_reports(reports, args.plot)
        print(f"Saved equity curves to {args.plot}")
    return reports


if __name__ == "__main__":
    main()
