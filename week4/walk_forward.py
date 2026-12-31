"""Walk-forward test of the Q-learning agent: is there an edge outside the one year (2022) in the README table?

For every stock and test year the ``features`` agent is trained on the four calendar years before it and then runs
greedily through the test year. Two baselines trade the same days:

* buy-and-hold: one share from the first day to the last
* same exposure: a constant fraction of a share, equal to the fraction of days the agent held one. It earns whatever
  comes from being in the market that much, so only the difference to it can be called timing skill.

P&L is given in percent of the first price of the test year, so that stocks and years can be averaged. The stocks,
years and seeds were fixed before the first run. Usage::

    python week4/walk_forward.py            # downloads prices, about 10 minutes, writes walk_forward_results.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from final_project import MarketFeatureState, buy_and_hold, load_prices, run_greedy_policy, train

OUT = Path(__file__).resolve().parent / "walk_forward_results.json"
TICKERS = ("AAPL", "MSFT", "JPM", "XOM", "KO")
YEARS = tuple(range(2012, 2026))
SEEDS = tuple(range(5))
TRAIN_YEARS = 4


class CachedFeatures(MarketFeatureState):
    """The same states as MarketFeatureState, computed once per price series instead of at every step."""

    def __init__(self, prices: np.ndarray):
        super().__init__()
        parent = super()
        self.codes = [parent.encode(prices, t, 0) if t >= self.warmup else -1 for t in range(len(prices))]

    def encode(self, prices: np.ndarray, t: int, stock: int) -> int:
        return self.codes[t] + stock


def exposure(values: np.ndarray, prices: np.ndarray) -> float:
    """Fraction of the days on which the agent held the share, read from its portfolio values."""
    moves, gains = np.diff(prices), np.diff(values)
    moved = moves != 0
    return float(np.isclose(gains[moved], moves[moved], rtol=1e-3, atol=1e-6).mean())


def evaluate(train_prices: np.ndarray, test_prices: np.ndarray, seeds=SEEDS, episodes: int = 200) -> list[dict]:
    """Train on ``train_prices``, trade ``test_prices``; the end of the training prices is feature history."""
    prices = np.concatenate([train_prices, test_prices])
    split = len(train_prices)
    train_encoder, encoder = CachedFeatures(train_prices), CachedFeatures(prices)
    to_percent = 100 / test_prices[0]
    hold = (buy_and_hold(prices, start=split).final_value - 10_000) * to_percent
    rows = []
    for seed in seeds:
        q = train(train_prices, train_encoder, episodes=episodes, seed=seed)
        result = run_greedy_policy(prices, encoder, q, start=split)
        held = exposure(result.values, test_prices)
        rows.append({"seed": seed, "agent": round((result.final_value - 10_000) * to_percent, 2),
                     "buy_and_hold": round(hold, 2), "same_exposure": round(held * hold, 2),
                     "exposure": round(held, 3), "trades": result.n_trades})
    return rows


def summarise(rows: list[dict]) -> dict:
    """Average over seeds first: seeds share their prices, so only the stock-years are separate cases."""
    cases: dict[tuple, list[dict]] = {}
    for r in rows:
        cases.setdefault((r["ticker"], r["year"]), []).append(r)
    mean = {k: np.array([np.mean([r[k] for r in case]) for case in cases.values()])
            for k in ("agent", "buy_and_hold", "same_exposure", "exposure", "trades")}
    years = np.array([year for _, year in cases])
    skill = mean["agent"] - mean["same_exposure"]
    # the stocks move together within a year, so whole years are resampled
    rng = np.random.default_rng(0)
    by_year = [skill[years == y] for y in np.unique(years)]
    boot = [np.concatenate([by_year[i] for i in rng.integers(len(by_year), size=len(by_year))]).mean()
            for _ in range(10_000)]

    def block(mask):
        return {"stock_years": int(mask.sum()), **{k: round(float(v[mask].mean()), 2) for k, v in mean.items()},
                "beats_buy_and_hold": int((mean["agent"] > mean["buy_and_hold"])[mask].sum()),
                "beats_same_exposure": int((skill > 0)[mask].sum())}

    up = mean["buy_and_hold"] > 0
    return {"all": block(np.ones(len(up), bool)), "rising": block(up), "falling": block(~up),
            "timing_skill": round(float(skill.mean()), 2),
            "timing_skill_95ci": [round(float(q), 2) for q in np.percentile(boot, [2.5, 97.5])]}


def year_windows(year_of: np.ndarray, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the training days (the ``TRAIN_YEARS`` years before ``year``) and of the test days (``year``)."""
    year_of = np.asarray(year_of)
    return (year_of >= year - TRAIN_YEARS) & (year_of < year), year_of == year


def job(args):
    ticker, year, train_prices, test_prices, episodes = args
    return [{"ticker": ticker, "year": year, **r} for r in evaluate(train_prices, test_prices, episodes=episodes)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    jobs = []
    for ticker in TICKERS:
        prices = load_prices(ticker, f"{YEARS[0] - TRAIN_YEARS}-01-01", f"{YEARS[-1] + 1}-01-01")
        year_of, values = prices.index.year, prices.to_numpy()
        for year in YEARS:
            train_days, test_days = year_windows(year_of, year)
            jobs.append((ticker, year, values[train_days], values[test_days], args.episodes))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    summary = summarise(rows)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
