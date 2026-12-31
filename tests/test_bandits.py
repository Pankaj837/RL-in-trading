from pathlib import Path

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
    assert a["eps-greedy (0.1)"][2] > a["greedy"][2]


def test_optimistic_start_is_not_erased_by_the_first_pull():
    # With a sample average the first pull would replace Q1, so every Q1 would give the same run.
    def actions(q1):
        rng = np.random.default_rng(3)
        bandits, _ = wb.make_testbed(10, rng)
        return wb.run_optimistic_greedy(bandits, Q1=q1, iters=200, rng=rng, return_actions=True)[1]

    assert actions(5) != actions(50)


def test_every_strategy_gets_the_same_testbeds_and_the_last_half_is_scored(monkeypatch):
    seen = {"few draws": [], "many draws": []}

    def fake(name, draws):
        def strategy(bandits, iters, rng):
            seen[name].append([b._Bandit__mean for b in bandits])
            rng.random(draws)
            for b in bandits[:draws]:
                b.pullLever()
            best = int(np.argmax(seen[name][-1]))
            return [0.0] * (iters // 2) + [1.0] * (iters // 2), [(best + 1) % 10] * (iters // 2) + [best] * (iters // 2)
        return strategy

    monkeypatch.setattr(wb, "STRATEGIES", {"few draws": fake("few draws", 1), "many draws": fake("many draws", 9)})
    results = wb.compare(runs=4, iters=10)
    assert seen["few draws"] == seen["many draws"]
    assert len({tuple(m) for m in seen["few draws"]}) == 4  # but every run has a new one
    assert results["few draws"] == (1.0, 0.0, 100.0)


def test_ucb_follows_its_formula():
    means, c, steps = [1.0, 0.9, 0.2], 2, 120
    bandits = [wb.Bandit(m, 0.0) for m in means]  # no reward noise, so after the first pulls Q equals the means
    _, actions = wb.run_ucb(bandits, c=c, iters=steps, rng=np.random.default_rng(0), return_actions=True)
    counts = np.bincount(actions[:3], minlength=3)
    assert counts.tolist() == [1, 1, 1]
    for t in range(4, steps + 1):
        expected = int(np.argmax(np.array(means) + c * np.sqrt(np.log(t) / counts)))
        assert actions[t - 1] == expected, t
        counts[expected] += 1


def test_the_estimate_is_the_sample_average():
    last = {}

    def select(Q, N, t):
        last["Q"] = list(Q)
        return 0

    rng = np.random.default_rng(4)
    rewards, _ = wb._run([wb.Bandit(1.0, 1.0, rng)], 20, rng, 0.0, select)
    assert last["Q"][0] == pytest.approx(np.mean(rewards[:-1]))


def test_week2_table_is_what_the_script_gives(monkeypatch):
    """The full run takes about half a minute, so only two rows are repeated here."""
    notes = (Path(__file__).resolve().parent.parent / "week2" / "week2.md").read_text(encoding="utf-8")
    rows = {"optimistic greedy (Q1=5)": "Optimistic greedy (Q1 = 5)", "UCB (c=2)": "UCB (c = 2)"}
    monkeypatch.setattr(wb, "STRATEGIES", {name: wb.STRATEGIES[name] for name in rows})
    for name, (reward, std_error, optimal) in wb.compare().items():
        assert f"| {rows[name]} | {reward:.3f} ± {std_error:.3f} | {optimal:.1f}% |" in notes
