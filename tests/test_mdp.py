import pytest

import Assignment3 as a3


def test_slippery_walk_is_valid_and_optimal_policy_goes_right():
    a3.check_mdp(a3.swf_mdp)
    V, policy = a3.value_iteration(a3.swf_mdp, gamma=1.0)
    assert V[0] == V[6] == 0.0
    inner = [V[s] for s in range(1, 6)]
    assert inner == sorted(inner) and 0.0 < inner[0] < inner[-1] < 1.0
    assert all(policy[s] == "Right" for s in range(1, 6))
    assert V[1] == pytest.approx(0.6676, abs=1e-4)


def test_check_mdp_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        a3.check_mdp({0: {"a": [(0.5, 0, 0, True)]}})
    with pytest.raises(ValueError):
        a3.check_mdp({0: {"a": [(1.0, 7, 0, True)]}})


def test_frozen_lake_mdp():
    pytest.importorskip("gymnasium")
    mdp = a3.build_frozen_lake_mdp()
    assert len(mdp) == 16 and set(mdp[0]) == set(a3.FROZEN_LAKE_ACTIONS)
    a3.check_mdp(mdp)
    V, _ = a3.value_iteration(mdp, gamma=0.99)
    assert V[0] == pytest.approx(0.542, abs=1e-3)
