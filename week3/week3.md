# Week 3 — Markov Decision Processes and RL Formulation

## **Overview**
Week 3 focused on the mathematical formulation of Reinforcement Learning problems using **Markov Decision Processes (MDPs)**. The goal was to understand how environments, policies, rewards, and value functions are formally defined and how they interact in sequential decision-making tasks.

---

## **Topics Covered**

### **Markov Decision Processes (MDPs)**
- Definition of an MDP as a tuple (S, A, P, R, γ)
- States, actions, transition probabilities, and reward functions
- Role of the discount factor in long-term decision making

---

### **Policies and Value Functions**
- Policy as a mapping from states to actions
- State-value function and action-value function
- Relationship between policies and expected returns

---

### **Bellman Equations**
- Bellman expectation equation
- Recursive structure of value functions
- Importance of Bellman equations in RL algorithms

---

### **Assignment Work** ([`Assignment3.py`](Assignment3.py))
- Wrote the **Slippery Walk Five** MDP by hand as a transition table `{state: {action: [(prob, next_state, reward, done)]}}`
- Extracted the **FrozenLake-v1** (4x4, slippery) transition table from Gymnasium into the same format
- Checked both tables (probabilities sum to 1) and solved them with **value iteration**: the optimal Slippery Walk
  policy is "Right" in every non-terminal state (V* from 0.668 next to the left end to 0.997 next to the goal, γ = 1),
  and the FrozenLake start state has V* = 0.542 at γ = 0.99

---

### **Financial Data Exploration (Overview)**
- Introduction to financial time-series data
- Understanding terms like close price, adjusted close, rolling mean, and volume
- Basic interpretation of trends and patterns in financial datasets

---

## **Key Learnings**
- MDPs provide a rigorous framework for modeling RL problems
- Value functions quantify long-term rewards under a policy
- Bellman equations form the foundation of most RL algorithms
- Financial data can be modeled and analyzed using RL-related concepts

---

## **Conclusion & Next Steps**
Week 3 established the theoretical backbone required for advanced reinforcement learning algorithms. The concepts learned here are essential for understanding value iteration, policy iteration, and deep reinforcement learning methods explored later in the project.
This concludes the content covered up to Week 3 for the midterm report. Further progress and materials will be added in subsequent weeks.
