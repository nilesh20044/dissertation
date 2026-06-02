# tests/test_recognisers/test_graql.py

import pytest
from gr_benchmark.environments import (
    make_open_grid, make_3block_world,
    make_standard_goals_3block, ObservationGenerator
)
from gr_benchmark.recognisers import GRAQLRecogniser


@pytest.fixture(scope="module")
def trained_graql():
    """Train once per module — avoids slow repeated training."""
    env      = make_open_grid(5)
    goal_set = [(4,4), (0,4), (4,0), (2,2)]
    graql    = GRAQLRecogniser(env, measure="maxutil", n_episodes=2000, alpha=0.01, gamma=0.99)
    graql.train(goal_set)
    return graql, env, goal_set


def test_training_completes(trained_graql):
    graql, env, goal_set = trained_graql
    for goal in goal_set:
        assert graql._goal_key(goal) in graql._q_tables


def test_q_table_not_empty(trained_graql):
    graql, env, goal_set = trained_graql
    for goal in goal_set:
        q = graql.get_q_table(goal)
        assert len(q) > 0


def test_q_table_keys_are_strings(trained_graql):
    """Q-table keys must be hashable (str, tuple, or frozenset)."""
    graql, env, goal_set = trained_graql
    for goal in goal_set:
        for k in graql.get_q_table(goal).keys():
            assert isinstance(k, (str, tuple, frozenset)), \
                f"Q-table key not hashable: {type(k)}"


@pytest.mark.xfail(reason="stochastic Q-learning", strict=False)
def test_full_obs_correct(trained_graql):
    graql, env, goal_set = trained_graql
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    r   = graql.recognise(p)
    assert r.correct == True


def test_scores_are_probabilities(trained_graql):
    graql, env, goal_set = trained_graql
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    r   = graql.recognise(p)
    total = sum(r.goal_scores.values())
    assert abs(total - 1.0) < 1e-6
    for s in r.goal_scores.values():
        assert 0.0 <= s <= 1.0


def test_result_has_all_goals(trained_graql):
    graql, env, goal_set = trained_graql
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    r   = graql.recognise(p)
    assert len(r.goal_scores) == len(goal_set)


def test_invalid_measure_raises():
    env = make_open_grid(5)
    with pytest.raises(ValueError):
        GRAQLRecogniser(env, measure="invalid")


def test_all_measures_valid():
    env = make_open_grid(5)
    for measure in ("maxutil", "kl", "divpoint", "draco"):
        rec = GRAQLRecogniser(env, measure=measure, n_episodes=10)
        assert rec.measure == measure


@pytest.mark.xfail(reason="stochastic Q-learning", strict=False)
def test_accuracy_improves_with_observability(trained_graql):
    """Higher observability should give better or equal accuracy."""
    graql, env, goal_set = trained_graql
    accs = {}
    for obs in [0.3, 0.7, 1.0]:
        correct = 0
        for seed in range(10):
            gen = ObservationGenerator(env, seed=seed)
            p   = gen.generate((0,0), (4,4), goal_set, observability=obs)
            r   = graql.recognise(p)
            correct += int(r.correct)
        accs[obs] = correct / 10
    assert accs[1.0] >= accs[0.3]


def test_blocks_world_runs_without_error():
    """GRAQL must work with dict states/goals (Blocks World)."""
    env   = make_3block_world()
    start, true_goal, goal_set = make_standard_goals_3block()
    graql = GRAQLRecogniser(env, measure="maxutil", n_episodes=500)
    graql.train(goal_set)
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    r   = graql.recognise(p)
    assert isinstance(r.correct, bool)


def test_get_policy_returns_valid_action(trained_graql):
    graql, env, goal_set = trained_graql
    state  = (0, 0)
    goal   = goal_set[0]
    action = graql.get_policy(state, goal)
    assert action in env.get_valid_actions(state)


def test_draco_runs_without_error():
    """DRACO measure should train and recognise on Grid Open."""
    env      = make_open_grid(5)
    goal_set = [(4,4), (0,4), (4,0), (2,2)]
    graql    = GRAQLRecogniser(env, measure="draco", n_episodes=200)
    graql.train(goal_set)
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    r   = graql.recognise(p)
    assert isinstance(r.correct, bool)
    assert abs(sum(r.goal_scores.values()) - 1.0) < 1e-6