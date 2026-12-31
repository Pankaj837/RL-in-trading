"""Fast, offline tests for the Q-learning trading agent (synthetic prices, yfinance is never called)."""

import numpy as np
import pandas as pd
import pytest

import final_project as fp


def series(values, start="2020-01-01"):
    return pd.Series(np.asarray(values, dtype=float), index=pd.bdate_range(start, periods=len(values)))


# ----------------------------------------------------------------------------------------------- environment
def test_buy_then_hold_rewards_price_changes():
    env = fp.TradingEnv([10.0, 12.0, 11.0, 15.0], initial_cash=100.0)
    t, r, done = env.step(fp.BUY)
    assert (t, r, done) == (1, 2.0, False)
    assert env.cash == 90.0 and env.stock == 1
    t, r, done = env.step(fp.HOLD)
    assert (t, r, done) == (2, -1.0, False)
    t, r, done = env.step(fp.SELL)  # sold at 11, so the move to 15 is missed
    assert (t, r, done) == (3, 0.0, True)
    assert env.portfolio_value() == pytest.approx(101.0)
    assert env.n_trades == 2


def test_buy_while_holding_does_not_charge_again():
    env = fp.TradingEnv([10.0, 10.0, 10.0], initial_cash=100.0)
    env.step(fp.BUY)
    env.step(fp.BUY)
    assert env.cash == 90.0 and env.stock == 1 and env.n_trades == 1


def test_sell_when_flat_and_unaffordable_buy_are_no_ops():
    env = fp.TradingEnv([50.0, 60.0, 70.0], initial_cash=40.0)
    _, r1, _ = env.step(fp.SELL)
    _, r2, _ = env.step(fp.BUY)  # cannot afford a 60 share with 40 cash
    assert r1 == r2 == 0.0 and env.cash == 40.0 and env.stock == 0


def test_rewards_sum_to_total_pnl():
    rng = np.random.default_rng(1)
    prices = 100 + np.cumsum(rng.normal(size=50))
    env = fp.TradingEnv(prices, initial_cash=1_000.0)
    total = 0.0
    while not env.done:
        _, r, _ = env.step(int(rng.integers(3)))
        total += r
    assert total == pytest.approx(env.portfolio_value() - 1_000.0)


def test_episode_ends_on_last_price_and_rejects_bad_input():
    env = fp.TradingEnv([1.0, 2.0])
    _, _, done = env.step(fp.HOLD)
    assert done and env.t == 1
    with pytest.raises(RuntimeError):
        env.step(fp.HOLD)
    with pytest.raises(ValueError):
        fp.TradingEnv([1.0, 2.0]).step(3)
    with pytest.raises(ValueError):
        fp.TradingEnv([1.0])


def test_start_offset():
    env = fp.TradingEnv([5.0, 6.0, 7.0, 8.0], start=2)
    assert env.reset() == 2
    env.step(fp.BUY)
    assert env.done and env.portfolio_value() == pytest.approx(env.initial_cash + 1.0)


# ----------------------------------------------------------------------------------------------- Q-learning
def test_q_update_bootstraps_only_when_not_terminal():
    Q = np.zeros((2, 3))
    Q[1] = [0.0, 4.0, 2.0]
    fp.q_update(Q, 0, fp.BUY, r=1.0, s_next=1, done=False, alpha=0.5, gamma=0.9)
    assert Q[0, fp.BUY] == pytest.approx(0.5 * (1.0 + 0.9 * 4.0))
    fp.q_update(Q, 0, fp.SELL, r=1.0, s_next=1, done=True, alpha=0.5, gamma=0.9)
    assert Q[0, fp.SELL] == pytest.approx(0.5)


def test_agent_learns_to_buy_and_hold_a_rising_price():
    prices = np.linspace(10, 20, 30)
    enc = fp.TimeIndexState(len(prices))
    Q = fp.train(prices, enc, episodes=300, seed=0)
    res = fp.run_greedy_policy(prices, enc, Q)
    assert res.final_value == pytest.approx(fp.buy_and_hold(prices).final_value)
    assert res.n_trades == 1


def test_agent_stays_in_cash_on_a_falling_price():
    prices = np.linspace(20, 10, 30)
    enc = fp.TimeIndexState(len(prices))
    Q = fp.train(prices, enc, episodes=300, seed=0)
    res = fp.run_greedy_policy(prices, enc, Q, initial_cash=1_000.0)
    assert res.final_value == pytest.approx(1_000.0)
    assert res.n_trades == 0


def test_training_is_reproducible_with_a_seed():
    prices = 50 + np.cumsum(np.random.default_rng(3).normal(size=60))
    enc = fp.TimeIndexState(len(prices))
    q1 = fp.train(prices, enc, episodes=20, seed=7)
    np.testing.assert_array_equal(q1, fp.train(prices, enc, episodes=20, seed=7))


def test_buy_and_hold_matches_original_formula():
    prices = [100.0, 90.0, 130.0]
    res = fp.buy_and_hold(prices, initial_cash=10_000.0)
    assert res.final_value == 10_000.0 - 100.0 + 130.0
    np.testing.assert_allclose(res.values, [10_000.0, 9_990.0, 10_030.0])


# ----------------------------------------------------------------------------------------------- feature state
def test_feature_state_uses_only_past_prices():
    rng = np.random.default_rng(0)
    prices = 100 + np.cumsum(rng.normal(size=80))
    enc = fp.MarketFeatureState()
    altered = prices.copy()
    altered[41:] *= 3.0  # change the future only
    for t in range(enc.warmup, 41):
        for stock in (0, 1):
            assert enc.encode(prices, t, stock) == enc.encode(altered, t, stock)


def test_feature_state_range_and_warmup():
    prices = 100 + np.cumsum(np.random.default_rng(2).normal(size=200))
    enc = fp.MarketFeatureState()
    states = {enc.encode(prices, t, s) for t in range(enc.warmup, len(prices)) for s in (0, 1)}
    assert min(states) >= 0 and max(states) < enc.n_states
    with pytest.raises(ValueError):
        enc.encode(prices, enc.warmup - 1, 0)


# ----------------------------------------------------------------------------------------------- experiment / CLI
def test_out_of_sample_split_is_disjoint():
    prices = series(100 + np.cumsum(np.random.default_rng(4).normal(size=300)))
    train_rep, test_rep = fp.run_experiment(prices, state="features", split_date="2020-10-01", episodes=5, seed=0)
    assert pd.Timestamp(train_rep.last_date) < pd.Timestamp("2020-10-01") <= pd.Timestamp(test_rep.first_date)
    assert test_rep.last_date == str(prices.index[-1].date())
    assert len(test_rep.agent.values) == len(test_rep.baseline.values) == int((prices.index >= "2020-10-01").sum())


def test_time_state_rejects_split():
    prices = series(np.linspace(1, 2, 100))
    with pytest.raises(ValueError):
        fp.run_experiment(prices, state="time", split_date="2020-03-01")
    with pytest.raises(SystemExit):
        fp.main(["--split-date", "2020-03-01"], price_loader=lambda *a: prices)


def test_main_defaults_reproduce_original_setup(capsys, tmp_path):
    calls = []

    def fake_loader(ticker, start, end):
        calls.append((ticker, start, end))
        return series(np.linspace(100, 120, 40))

    out_png = tmp_path / "equity.png"
    (report,) = fp.main(["--episodes", "50", "--plot", str(out_png)], price_loader=fake_loader)
    assert calls == [("AAPL", "2018-01-01", "2023-01-01")]
    assert report.baseline.final_value == pytest.approx(10_000.0 + 20.0)
    assert out_png.exists()
    args = fp.parse_args([])
    assert (args.episodes, args.alpha, args.gamma, args.epsilon, args.state) == (200, 0.1, 0.95, 0.1, "time")
    assert "Buy-and-hold" in capsys.readouterr().out


def test_prices_after_the_split_do_not_reach_training():
    prices = series(100 + np.cumsum(np.random.default_rng(4).normal(size=300)))
    changed = prices.copy()
    changed[changed.index >= "2020-10-01"] *= np.linspace(0.5, 2.0, int((changed.index >= "2020-10-01").sum()))
    reports = [fp.run_experiment(p, state="features", split_date="2020-10-01", episodes=20, seed=0)
               for p in (prices, changed)]
    np.testing.assert_array_equal(reports[0][0].agent.values, reports[1][0].agent.values)
    assert not np.array_equal(reports[0][1].baseline.values, reports[1][1].baseline.values)


def test_training_uses_the_discount_factor():
    prices, enc = [10.0, 12.0, 15.0], fp.TimeIndexState(3)
    q = fp.train(prices, enc, episodes=2000, gamma=0.5, seed=0)
    assert q[enc.encode(prices, 0, 0), fp.BUY] == pytest.approx(2.0 + 0.5 * 3.0, abs=1e-3)


def test_feature_state_of_known_prices():
    enc = fp.MarketFeatureState()
    up, down = np.linspace(100, 150, 25), np.linspace(150, 100, 25)
    assert enc.encode(up, 24, 0) == (4 * 2 + 1) * 2      # highest momentum bucket, above the average, no share
    assert enc.encode(down, 24, 1) == 1                  # lowest momentum bucket, below the average, one share


def test_buy_and_hold_must_be_affordable():
    with pytest.raises(ValueError, match="does not cover"):
        fp.buy_and_hold([150.0, 200.0], initial_cash=100.0)
