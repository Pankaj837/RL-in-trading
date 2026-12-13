"""Week 3: MDPs as transition dictionaries, plus value iteration to check them.

Each MDP is ``{state: {action: [(probability, next_state, reward, done), ...]}}``, the same layout as Gym's
``env.unwrapped.P``.

Run ``python week3/Assignment3.py`` to validate both MDPs and print their optimal values and policies.
"""

from __future__ import annotations

# Environment 1 - Slippery Walk Five (states 0 and 6 are terminal; reaching 6 pays +1)
swf_mdp = {
    0: {
        "Right": [(1, 0, 0, True)],
        "Left": [(1, 0, 0, True)],
    },
    1: {
        "Right": [(1 / 2, 2, 0, False), (1 / 3, 1, 0, False), (1 / 6, 0, 0, True)],
        "Left": [(1 / 2, 0, 0, True), (1 / 3, 1, 0, False), (1 / 6, 2, 0, False)],
    },
    2: {
        "Right": [(1 / 2, 3, 0, False), (1 / 3, 2, 0, False), (1 / 6, 1, 0, False)],
        "Left": [(1 / 2, 1, 0, False), (1 / 3, 2, 0, False), (1 / 6, 3, 0, False)],
    },
    3: {
        "Right": [(1 / 2, 4, 0, False), (1 / 3, 3, 0, False), (1 / 6, 2, 0, False)],
        "Left": [(1 / 2, 2, 0, False), (1 / 3, 3, 0, False), (1 / 6, 4, 0, False)],
    },
    4: {
        "Right": [(1 / 2, 5, 0, False), (1 / 3, 4, 0, False), (1 / 6, 3, 0, False)],
        "Left": [(1 / 2, 3, 0, False), (1 / 3, 4, 0, False), (1 / 6, 5, 0, False)],
    },
    5: {
        "Right": [(1 / 2, 6, 1, True), (1 / 3, 5, 0, False), (1 / 6, 4, 0, False)],
        "Left": [(1 / 2, 4, 0, False), (1 / 3, 5, 0, False), (1 / 6, 6, 1, True)],
    },
    6: {
        "Right": [(1, 6, 0, True)],
        "Left": [(1, 6, 0, True)],
    },
}


# Environment 2 - Frozen Lake (4x4, slippery), extracted from Gymnasium
FROZEN_LAKE_ACTIONS = ["Left", "Down", "Right", "Up"]


def build_frozen_lake_mdp(is_slippery: bool = True) -> dict:
    """Convert Gymnasium's FrozenLake-v1 transition table into the dictionary format above."""
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
    P = env.unwrapped.P  # the raw table lives on the unwrapped env, not on the TimeLimit/OrderEnforcing wrappers
    env.close()

    fl_mdp = {}
    for state in range(len(P)):
        fl_mdp[state] = {
            action: [(prob, next_state, reward, done) for prob, next_state, reward, done in P[state][a_idx]]
            for a_idx, action in enumerate(FROZEN_LAKE_ACTIONS)
        }
    return fl_mdp


def check_mdp(mdp: dict, tol: float = 1e-9) -> None:
    """Raise ``ValueError`` if any action's transition probabilities do not sum to 1 or point to unknown states."""
    for state, actions in mdp.items():
        for action, transitions in actions.items():
            total = sum(p for p, *_ in transitions)
            if abs(total - 1.0) > tol:
                raise ValueError(f"state {state}, action {action}: probabilities sum to {total}")
            for _, next_state, _, _ in transitions:
                if next_state not in mdp:
                    raise ValueError(f"state {state}, action {action}: unknown next state {next_state}")


def value_iteration(mdp: dict, gamma: float = 1.0, theta: float = 1e-10, max_iters: int = 100_000):
    """Return the optimal state values and a greedy policy ``{state: action}``.

    Transitions flagged ``done`` do not bootstrap from the next state's value.
    """

    def q_value(V, transitions):
        return sum(p * (r + gamma * V[s2] * (not done)) for p, s2, r, done in transitions)

    V = {s: 0.0 for s in mdp}
    for _ in range(max_iters):
        delta = 0.0
        for s, actions in mdp.items():
            best = max(q_value(V, transitions) for transitions in actions.values())
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < theta:
            break
    policy = {s: max(actions, key=lambda a, s=s: q_value(V, mdp[s][a])) for s, actions in mdp.items()}
    return V, policy


if __name__ == "__main__":
    check_mdp(swf_mdp)
    V, policy = value_iteration(swf_mdp, gamma=1.0)
    print("Slippery Walk Five (gamma = 1.0)")
    for s in swf_mdp:
        print(f"  state {s}: V* = {V[s]:.4f}  best action = {policy[s]}")

    fl_mdp = build_frozen_lake_mdp()
    check_mdp(fl_mdp)
    V, policy = value_iteration(fl_mdp, gamma=0.99)
    print("\nFrozenLake-v1 4x4 slippery (gamma = 0.99): V* by grid cell")
    for row in range(4):
        print("  " + "  ".join(f"{V[4 * row + col]:.3f}" for col in range(4)))
    print("Greedy policy:")
    for row in range(4):
        print("  " + " ".join(f"{policy[4 * row + col]:>5}" for col in range(4)))
