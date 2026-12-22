"""Offline tests for the walk-forward evaluation, and a check that the README quotes the saved results."""
import json
from pathlib import Path

import numpy as np
import pytest

import walk_forward as wf
from final_project import MarketFeatureState, run_greedy_policy, train

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def prices():
    return 50 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.015, 400)))


def test_cached_features_give_the_same_agent(prices):
    plain, cached = MarketFeatureState(), wf.CachedFeatures(prices)
    q = train(prices, plain, episodes=3, seed=1)
    np.testing.assert_array_equal(q, train(prices, cached, episodes=3, seed=1))
    np.testing.assert_array_equal(run_greedy_policy(prices, plain, q).values,
                                  run_greedy_policy(prices, cached, q).values)


def test_exposure_counts_the_days_held():
    prices = np.array([10.0, 11, 9, 12, 13])
    values = 10_000 + np.array([0.0, 1, 1, 4, 4])  # in on days 0 and 2, out on days 1 and 3
    assert wf.exposure(values, prices) == 0.5


def test_test_year_prices_do_not_reach_training(prices, monkeypatch):
    seen = []
    real = wf.train
    monkeypatch.setattr(wf, "train", lambda p, *a, **k: seen.append(p.copy()) or real(p, *a, **k))
    wf.evaluate(prices[:300], prices[300:], seeds=(0,), episodes=1)
    np.testing.assert_array_equal(seen[0], prices[:300])


def test_an_agent_that_always_holds_has_no_timing_skill():
    rows = [{"ticker": "A", "year": y, "seed": 0, "agent": g, "buy_and_hold": g, "same_exposure": g, "exposure": 1.0,
             "trades": 1} for y, g in ((2020, 5.0), (2021, -3.0))]
    summary = wf.summarise(rows)
    assert summary["timing_skill"] == 0 and summary["timing_skill_95ci"] == [0, 0]
    assert summary["rising"]["stock_years"] == summary["falling"]["stock_years"] == 1


def test_readme_quotes_the_saved_results():
    saved = json.loads(wf.OUT.read_text(encoding="utf-8"))
    summary = wf.summarise(saved["rows"])
    assert summary == saved["summary"]
    assert len(saved["rows"]) == len(wf.TICKERS) * len(wf.YEARS) * len(wf.SEEDS)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = " ".join(readme.replace("−", "-").split())
    for name in ("all", "rising", "falling"):
        b = summary[name]
        row = (f"| {b['stock_years']} | {b['agent']:+.1f}% | {b['buy_and_hold']:+.1f}% | {b['same_exposure']:+.1f}% | "
               f"{b['beats_buy_and_hold']} | {b['beats_same_exposure']} |")
        assert row in readme, row
    low, high = summary["timing_skill_95ci"]
    assert f"{summary['timing_skill']:+.1f} points (95% interval {low:+.1f} to {high:+.1f}, resampling years)" in readme
    trades = summary["all"]["trades"]
    assert f"{trades:.0f} trades a year" in readme
    assert f"about {summary['timing_skill'] / trades:.2f}% per trade" in readme
