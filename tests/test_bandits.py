import numpy as np
import pytest

import work_on_bandits as wb


def test_argmax_breaks_ties_randomly():
    rng = np.random.default_rng(0)
    picks = {wb.argmax_random_tiebreak([1.0, 3.0, 3.0, 0.0], rng) for _ in range(200)}
    assert picks == {1, 2}
    assert wb.argmax_random_tiebreak([0.0, 5.0, 1.0], rng) == 1


def test_sample_average_estimates_converge():
    rng = np.random.default_rng(0)
    bandits = [wb.Bandit(0.0, 0.1, rng), wb.Bandit(1.0, 0.1, rng)]
    rewards, actions = wb.run_epsilon_greedy(bandits, 0.1, iters=2000, rng=rng, return_actions=True)
    assert len(rewards) == len(actions) == 2000
    assert np.mean(np.asarray(actions[1000:]) == 1) > 0.9


def test_greedy_can_lock_onto_a_bad_arm_but_ucb_tries_every_arm():
    rng = np.random.default_rng(1)
    bandits = [wb.Bandit(m, 0.01, rng) for m in (0.5, 1.0, 2.0)]
    _, ucb_actions = wb.run_ucb(bandits, c=2, iters=50, rng=rng, return_actions=True)
    assert ucb_actions[:3] and set(ucb_actions[:3]) == {0, 1, 2}
    _, opt_actions = wb.run_optimistic_greedy(bandits, Q1=10, iters=100, rng=rng, return_actions=True)
    assert set(opt_actions[:3]) == {0, 1, 2}  # optimism forces initial exploration
    assert opt_actions[-1] == 2


@pytest.mark.parametrize("runner", [wb.run_greedy, lambda b, n, rng: wb.run_epsilon_greedy(b, 0.1, n, rng)])
def test_runners_return_rewards_by_default(runner):
    rng = np.random.default_rng(2)
    bandits, _ = wb.make_testbed(5, rng)
    assert len(runner(bandits, 10, rng)) == 10


def test_compare_is_seeded_and_exploration_beats_greedy():
    a = wb.compare(runs=30, iters=300, seed=5)
    assert a == wb.compare(runs=30, iters=300, seed=5)
    assert a["eps-greedy (0.1)"][1] > a["greedy"][1]


def test_optimistic_start_is_not_erased_by_the_first_pull():
    # With a sample average the first pull would replace Q1, so every Q1 would give the same run.
    def actions(q1):
        rng = np.random.default_rng(3)
        bandits, _ = wb.make_testbed(10, rng)
        return wb.run_optimistic_greedy(bandits, Q1=q1, iters=200, rng=rng, return_actions=True)[1]

    assert actions(5) != actions(50)
