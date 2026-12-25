# Week 2 — Introduction to Reinforcement Learning and Bandits

## **Overview**  
Week 2 introduced the fundamentals of **Reinforcement Learning (RL)** through simple yet important decision-making problems. The primary focus was on understanding how an agent interacts with an environment and learns from rewards, using the **Multi-Armed Bandit** problem as a starting point.

---

## **Topics Covered**  

### **Introduction to Reinforcement Learning**  
- Basic RL framework: agent, action, reward, environment  
- Difference between supervised learning and reinforcement learning  
- Role of reward signals in guiding learning  

The introductory lectures helped build intuition before moving to formal algorithms.

---

### **Multi-Armed Bandit Problem**  
- Understanding the bandit setup as a repeated decision-making problem  
- Exploration vs exploitation trade-off  
- Importance of balancing short-term reward and long-term performance  

The bandit problem was studied using examples from **Sutton and Barto (Chapters 1 & 2)**.

---

### **Greedy Algorithm**  
- Always selects the action with the highest estimated reward  
- Simple to implement but lacks exploration  
- Can converge to suboptimal actions due to insufficient exploration  

---

### **Epsilon-Greedy Algorithm**  
- Introduces exploration by choosing a random action with probability **ε**  
- Exploitation is performed with probability **(1 − ε)**  
- Helps avoid getting stuck with suboptimal actions  

---

## **Algorithms Implemented**  
- **Greedy** action selection (ties broken at random)  
- **Epsilon-greedy** action selection  
- **Optimistic initial values** (greedy with Q1 = 5, constant step size 0.1 as in Sutton & Barto fig. 2.3)  
- **UCB** (upper confidence bound, c = 2)  
- Reward estimation using incremental averaging (constant step size for the optimistic strategy)  

All strategies are implemented in [`work_on_bandits.py`](work_on_bandits.py) and compared on the same 10-armed testbed.

---

## **Experiments & Observations**  
Output of `python week2/work_on_bandits.py` (10-armed testbed with arm means drawn from N(0, 1), 200 runs x 1000
steps, seed 0; metrics averaged over the last 500 steps of each run):

| Strategy | Avg reward | % optimal action |
|---|---:|---:|
| Greedy | 0.981 | 27.5% |
| ε-greedy (ε = 0.01) | 1.312 | 58.9% |
| ε-greedy (ε = 0.1) | 1.359 | 76.8% |
| Optimistic greedy (Q1 = 5) | 1.465 | 85.2% |
| UCB (c = 2) | 1.551 | 84.5% |

- **Greedy policy** performs well initially but can fail if early estimates are misleading  
- **Epsilon-greedy policy** achieves better long-term performance due to exploration  
- Even small exploration (**small ε**) significantly improves average reward  
- **Optimistic initial values** make the greedy policy try every arm early on; in the last 500 steps it picks the
  optimal arm about as often as UCB (85.2% vs 84.5%) but earns a lower average reward (1.465 vs 1.551)  

---

## **Conclusion & Next Steps**  
Week 2 provided a solid introduction to reinforcement learning concepts using the multi-armed bandit problem. Implementing and comparing greedy and epsilon-greedy algorithms helped build intuition about exploration strategies.

In **Week 3**, the focus will shift to **Markov Decision Processes (MDPs)** and the mathematical formulation of reinforcement learning problems.

