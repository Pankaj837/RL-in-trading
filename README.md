# Reinforcement Learning in Trading (WiDS)

![CI](https://github.com/Pankaj837/RL-in-trading/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5)
![yfinance](https://img.shields.io/badge/data-yfinance-6001D2)
![License](https://img.shields.io/badge/License-MIT-green)

My week-by-week work for the **WiDS project "Reinforcement Learning in Trading"**: from Python and NumPy foundations,
through multi-armed bandits and MDPs, to a **tabular Q-learning agent that trades a real stock** and is benchmarked
against buy-and-hold.

## Final project: Q-learning trading agent ([`week4/final_project.py`](week4/final_project.py))

- **Data:** daily AAPL closing prices (split/dividend adjusted), 2018-01-01 to 2022-12-31, downloaded with `yfinance`
- **Environment:** long-only, one share at a time, starting with $10,000 cash. Actions are **Hold / Buy / Sell**; an
  action chosen on day *t* is filled at that day's close, and the reward is the **change in portfolio value** from
  day *t* to day *t + 1*
- **State:** the holding flag plus either
  - `time` (default, the original setup): the trading-day index, so the Q-table learns what to do on each date, or
  - `features`: a date-free state built only from past prices (5-day momentum bucket, price above/below its 20-day
    moving average), which can be applied to unseen dates
- **Agent:** tabular Q-learning (Bellman updates) with an ε-greedy policy: α = 0.1, γ = 0.95, ε = 0.1, 200 episodes,
  seeded for reproducibility
- **Evaluation:** the trained agent runs greedily (no exploration) and its final portfolio value is compared with a
  **buy-and-hold** baseline (buy one share on the first day, hold to the last). With `--split-date` the agent is
  trained only on data before that date and tested on the rest (out-of-sample)
- **Takeaway:** tabular Q-learning struggles with noisy, continuous market data; the first next step is a decaying step
  size (see the walk-forward test), then function approximation (deep RL), richer technical-indicator features, transaction costs and risk-aware rewards

```bash
python week4/final_project.py                                            # original setup: AAPL 2018-2022, in-sample
python week4/final_project.py --state features --split-date 2022-01-01   # train 2018-2021, test on 2022
python week4/final_project.py --ticker MSFT --episodes 500 --seed 1 --plot equity.png
python week4/walk_forward.py                                             # five stocks, 2012-2025 (about 10 minutes)
python week4/final_project.py --help                                     # all options
```

The script prints the agent's and the baseline's final portfolio value, P&L and number of trades for each period.

### Results

AAPL, prices downloaded with `yfinance` on 2026-12-14 (adjusted closes, so later downloads can differ slightly),
starting cash $10,000, one share at a time:

| Setup | Period | RL agent P&L | Buy-and-hold P&L |
|---|---|---:|---:|
| Original (`time` state, seed 42), in-sample | 2018-2022 | +$799.18 (523 trades) | +$87.35 |
| `features` state, out-of-sample, seed 42 | test 2022 | −$12.63 (22 trades) | −$50.10 |
| `features` state, out-of-sample, seeds 0-4 | test 2022 | −$8.76 to −$45.40 | −$50.10 |

- The in-sample number is memorization: the time-indexed agent learns what to do on each specific date it was
  trained on, which says nothing about future trading.
- Out of sample, the agent lost less than buy-and-hold in all six seeds, and none of them made money. Single results are
  very unstable, though: the walk-forward run below repeats seeds 0-4 on a later download of the same prices and gives
  −11.6% to +3.7% of the share price. 2022 was a falling year for AAPL, and the agent held the stock on few days. The next
  test shows what happens in other years.

### Walk-forward test: five stocks, 2012-2025

[`week4/walk_forward.py`](week4/walk_forward.py) repeats the out-of-sample test for AAPL, MSFT, JPM, XOM and KO in every
year from 2012 to 2025: train on the four years before, trade the test year, five seeds (350 runs, prices downloaded on
2026-12-23). P&L is in percent of the share price at the start of the year, before costs. "Same exposure" is a constant
fraction of a share equal to the fraction of days the agent held one, so it earns what being in the market that much earns
without any timing.

| Test years | Stock-years | Agent | Buy-and-hold | Same exposure | Agent beats buy-and-hold | Agent beats same exposure |
|---|---:|---:|---:|---:|---:|---:|
| All | 70 | +4.6% | +19.2% | +3.4% | 15 | 43 |
| Stock rose | 56 | +5.8% | +27.2% | +4.8% | 2 | 33 |
| Stock fell | 14 | −0.2% | −12.6% | −2.1% | 13 | 10 |

- **Buy-and-hold wins.** The agent holds the stock on only 16% of days. That protects it in falling years and costs it far
  more in rising ones; the 2022 result above is the favourable case.
- **This is not evidence of timing skill.** Against the same exposure the agent gains +1.2 points (95% interval +0.1 to
  +2.5, resampling years), but most of that comes from one stock: MSFT +4.8, the other four +0.4 on average. A t-interval
  over the 14 years (−0.2 to +2.7) includes zero. The agent also makes 56 trades a year, so a cost of about 0.02% per trade
  would cancel the gain, and it trades at the same closing price it decides on, which a real trader could not quite do.
- **The low exposure comes largely from the learner, not from the market.** In
  [`step_size_check.py`](week4/step_size_check.py), on 16 synthetic price series (random walks with
  a drift of 0.08% a day, nothing to time) the agent also held on only 20% of days and earned 5% against 17% for
  buy-and-hold. With a step size that shrinks with the visits (1/N^0.8 instead of 0.1), on the same series, it held on 62%
  of days and earned 17%. A constant step size follows the latest noisy rewards, so a few bad days can put it off buying.
- All five are large companies that are still successful today, which flatters buy-and-hold.

### Fixes compared with the first version of the script

The original notebook-style script was refactored into importable, tested functions. Along the way these bugs were
fixed, so numbers from the first version are not comparable:

- the `!pip install` notebook line made the file invalid Python
- the reward was the *total* portfolio value instead of the documented *change* in value
- the Q-table was indexed by day only, ignoring whether a share was held, although the write-up said the state
  included it
- **Buy** while already holding a share deducted the price again without adding a share (cash disappeared)
- the final transition bootstrapped from a non-existent next state; terminal updates no longer bootstrap
- no random seed was set

### Known limitations

- **Default run is in-sample.** With the default `time` state the agent is trained and evaluated on the same
  2018-2022 prices, so its result says how well it fits that history, not how it would trade in the future. Use
  `--state features --split-date ...` for an out-of-sample test.
- One share against $10,000 of cash keeps both strategies' returns small; there are no transaction costs, slippage
  or short selling, and cash earns no interest, although the agent is out of the market on most days.
- The default run is a single seed and ticker, which is not evidence of a trading edge; the walk-forward test above is the
  one to judge the agent by.

## Weekly progress

| Week | Topics | Code | Notes |
|---|---|---|---|
| 1 | Python for data work, NumPy broadcasting and vectorization, Pandas, Matplotlib | [`week1-numpy_assignment.py`](week1/week1-numpy_assignment.py), [`week1-pythonpractice.py`](week1/week1-pythonpractice.py) | [`week1.md`](week1/week1.md) |
| 2 | Exploration vs exploitation, multi-armed bandits (Sutton & Barto ch. 1-2): greedy, ε-greedy, optimistic initial values, UCB | [`work_on_bandits.py`](week2/work_on_bandits.py) | [`week2.md`](week2/week2.md) |
| 3 | MDPs, Bellman equations and value iteration, Gymnasium environments, financial time series | [`Assignment3.py`](week3/Assignment3.py) | [`week3.md`](week3/week3.md) |
| 4 | Q-learning trading agent vs buy-and-hold (final project) | [`final_project.py`](week4/final_project.py) | [`week4.md`](week4/week4.md) |

## Run it

```bash
pip install -r requirements.txt
python week1/week1-numpy_assignment.py
python week2/work_on_bandits.py         # compares bandit strategies on the 10-armed testbed (under a minute)
python week3/Assignment3.py             # validates the MDPs and solves them with value iteration
python week4/final_project.py           # downloads AAPL prices, trains the agent, compares with buy-and-hold
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests run offline in under a minute: the trading environment, the Q-learning update and the train/test split
are checked on synthetic price series (yfinance is never called), plus the bandit algorithms and both MDPs. CI runs
the same commands on every push.

## License

[MIT](LICENSE)
