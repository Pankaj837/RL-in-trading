# Reinforcement Learning in Trading (WiDS)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Gym](https://img.shields.io/badge/OpenAI-Gym-0081A5)
![yfinance](https://img.shields.io/badge/data-yfinance-6001D2)
![License](https://img.shields.io/badge/License-MIT-green)

My week-by-week work for the **WiDS project "Reinforcement Learning in Trading"**: from Python and NumPy foundations,
through multi-armed bandits and MDPs, to a **tabular Q-learning agent that trades a real stock** and is benchmarked
against buy-and-hold.

## Final project — Q-learning trading agent ([`week4/final-project.py`](week4/final-project.py))

- **Data:** daily AAPL closing prices, 2018–2022, downloaded with `yfinance`
- **Environment:** a custom trading environment; the state is the current price and whether a share is held, the
  actions are **Hold / Buy / Sell**, and the reward is the change in portfolio value
- **Agent:** tabular Q-learning with Bellman updates and an ε-greedy policy (ε = 0.1), trained for 200 episodes
- **Evaluation:** the trained agent runs greedily (no exploration) and its final portfolio value is compared with a
  **buy-and-hold** baseline
- **Takeaway:** tabular Q-learning struggles with noisy, continuous market data; the natural next steps are function
  approximation (deep RL), technical-indicator features, risk-aware rewards and an out-of-sample test period

Write-up: [`week4/week4.md`](week4/week4.md)

## Weekly progress

| Week | Topics | Code | Notes |
|---|---|---|---|
| 1 | Python for data work, NumPy broadcasting and vectorization, Pandas, Matplotlib | [`week1-numpy_assignment.py`](week1/week1-numpy_assignment.py), [`week1-pythonpractice.py`](week1/week1-pythonpractice.py) | [`week1.md`](week1/week1.md) |
| 2 | Exploration vs exploitation, multi-armed bandits (Sutton & Barto ch. 1–2), greedy vs ε-greedy | [`work_on_bandits.py`](week2/work_on_bandits.py) | [`week2.md`](week2/week2.md) |
| 3 | MDPs, value and policy iteration, Gym environments, financial time series (close, adjusted close, rolling means, dividends) | [`Assignment3.py`](week3/Assignment3.py) | [`week3.md`](week3/week3.md) |
| 4 | Q-learning trading agent vs buy-and-hold (final project) | [`final-project.py`](week4/final-project.py) | [`week4.md`](week4/week4.md) |

## Run it

```bash
pip install -r requirements.txt
python week2/work_on_bandits.py
python week4/final-project.py      # downloads AAPL prices, trains the agent, compares with buy-and-hold
```

## License

[MIT](LICENSE)
