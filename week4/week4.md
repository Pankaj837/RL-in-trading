# Week 4 — Reinforcement Learning for Trading (Final Project)

## **Overview**
Week 4 focuses on applying Reinforcement Learning to a real-world problem: **algorithmic stock trading**. A complete RL pipeline is built, starting from market data collection to training and evaluating a Q-learning–based trading agent.

This week serves as the **final assignment and project milestone**.

---

## **Key Components**

### **1. Market Data Acquisition**
- Historical stock price data downloaded using **yfinance**
- Closing prices extracted and preprocessed for RL compatibility

---

### **2. Custom Trading Environment**
- Designed a custom environment mimicking a trading setup: long-only, one share at a time, $10,000 starting cash
- Actions:
  - **Hold**
  - **Buy** (only when not holding)
  - **Sell** (only when holding)
- An action chosen on day *t* is filled at the day-*t* close; the reward is the change in portfolio value from day
  *t* to day *t + 1*
- State: the stock holding status (0 or 1) plus either
  - the trading-day index (`--state time`, the original setup), or
  - past-price features: 5-day momentum bucket and price vs its 20-day moving average (`--state features`)

---

### **3. Q-Learning Agent**
- Tabular Q-learning implementation
- Parameters:
  - Learning rate α = 0.1
  - Discount factor γ = 0.95
  - Exploration rate ε = 0.1
- ε-greedy policy used during training, 200 episodes, seeded random number generator

---

### **4. Training Process**
- Agent trained over multiple episodes
- Q-values updated using the Bellman equation
- Exploration lets the agent try every action in every state

---

### **5. Evaluation**
- Trained agent evaluated **without exploration**
- Final portfolio value computed
- Performance compared against a baseline strategy
- By default the agent is evaluated on the same period it was trained on (in-sample); `--split-date` trains on the
  earlier part of the data and tests on the later part (out-of-sample, `features` state only)

---

### **6. Buy-and-Hold Baseline**
- Buy one stock on the first day
- Hold until the last day
- Used as a benchmark to assess RL agent performance

---

## **Outcome**
- Demonstrated how RL can be applied to financial decision-making
- Showed limitations of tabular Q-learning in noisy markets: in a walk-forward test on five stocks, the agent lost to
  buy-and-hold in 55 of 70 stock-years (see the [README](../README.md#walk-forward-test-five-stocks-2012-2025))
- Established a strong foundation for extensions like:
  - Deep Reinforcement Learning
  - Technical indicators
  - Risk-aware reward functions

---

## **How to run**
```bash
python week4/final_project.py                                            # AAPL 2018-2022, in-sample
python week4/final_project.py --state features --split-date 2022-01-01   # out-of-sample test on 2022
```

## **Status**
This repository contains content **up to Week 4 (final project)**.
