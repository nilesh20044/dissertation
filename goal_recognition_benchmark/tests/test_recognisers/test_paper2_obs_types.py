# tests/test_recognisers/test_paper2_obs_types.py
"""
Tests for GRAQLStateOnlyRecogniser and GRAQLActionOnlyRecogniser.
These are the Figure 4 variants from Amado et al. AAAI-22.
"""

import pytest
from gr_benchmark.environments import (
    make_open_grid, make_3block_world,
    make_standard_goals_3block, ObservationGenerator
)
from gr_benchmark.recognisers.paper2_obs_types import (
    GRAQLStateOnlyRecogniser,
    GRAQLActionOnlyRecogniser,
)


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def grid_setup():
    env      = make_open_grid(5)
    goal_set = [(4, 4), (0, 4), (4, 0), (2, 2)]
    return env, goal_set


@pytest.fixture(scope="module")
def trained_state_only(grid_setup):
    env, goal_set = grid_setup
    rec = GRAQLStateOnlyRecogniser(env, n_episodes=500)
    rec.train(goal_set)
    return rec, env, goal_set


@pytest.fixture(scope="module")
def trained_action_only(grid_setup):
    env, goal_set = grid_setup
    rec = GRAQLActionOnlyRecogniser(env, n_episodes=500)
    rec.train(goal_set)
    return rec, env, goal_set


# ── 1. Construction ───────────────────────────────────────────────────────────

def test_state_only_name(grid_setup):
    env, _ = grid_setup
    rec = GRAQLStateOnlyRecogniser(env, n_episodes=10)
    assert rec.name == "GRAQL-StateOnly"


def test_action_only_name(grid_setup):
    env, _ = grid_setup
    rec = GRAQLActionOnlyRecogniser(env, n_episodes=10)
    assert rec.name == "GRAQL-ActionOnly"


def test_state_only_is_graql_subclass(grid_setup):
    from gr_benchmark.recognisers.graql1 import GRAQLRecogniser
    env, _ = grid_setup
    rec = GRAQLStateOnlyRecogniser(env, n_episodes=10)
    assert isinstance(rec, GRAQLRecogniser)


def test_action_only_is_graql_subclass(grid_setup):
    from gr_benchmark.recognisers.graql1 import GRAQLRecogniser
    env, _ = grid_setup
    rec = GRAQLActionOnlyRecogniser(env, n_episodes=10)
    assert isinstance(rec, GRAQLRecogniser)


# ── 2. Training ───────────────────────────────────────────────────────────────

def test_state_only_trains(trained_state_only):
    rec, env, goal_set = trained_state_only
    for goal in goal_set:
        assert rec._goal_key(goal) in rec._q_tables
        assert len(rec.get_q_table(goal)) > 0


def test_action_only_trains(trained_action_only):
    rec, env, goal_set = trained_action_only
    for goal in goal_set:
        assert rec._goal_key(goal) in rec._q_tables
        assert len(rec.get_q_table(goal)) > 0


def test_q_table_keys_are_strings_state_only(trained_state_only):
    rec, env, goal_set = trained_state_only
    for goal in goal_set:
        for k in rec.get_q_table(goal).keys():
            assert isinstance(k, (str, tuple, frozenset))


# ── 3. Recognition output validity ───────────────────────────────────────────

def test_state_only_returns_result(trained_state_only):
    rec, env, goal_set = trained_state_only
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert r is not None
    assert r.recogniser == "GRAQL-StateOnly"


def test_action_only_returns_result(trained_action_only):
    rec, env, goal_set = trained_action_only
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert r is not None
    assert r.recogniser == "GRAQL-ActionOnly"


def test_state_only_scores_sum_to_one(trained_state_only):
    rec, env, goal_set = trained_state_only
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    total = sum(r.goal_scores.values())
    assert abs(total - 1.0) < 1e-6


def test_action_only_scores_sum_to_one(trained_action_only):
    rec, env, goal_set = trained_action_only
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    total = sum(r.goal_scores.values())
    assert abs(total - 1.0) < 1e-6


def test_state_only_has_all_goals(trained_state_only):
    rec, env, goal_set = trained_state_only
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert len(r.goal_scores) == len(goal_set)


def test_action_only_has_all_goals(trained_action_only):
    rec, env, goal_set = trained_action_only
    gen = ObservationGenerator(env, seed=42)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert len(r.goal_scores) == len(goal_set)


def test_state_only_correct_is_bool(trained_state_only):
    rec, env, goal_set = trained_state_only
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)


def test_action_only_correct_is_bool(trained_action_only):
    rec, env, goal_set = trained_action_only
    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)


# ── 4. State-only only uses states (ignores actions) ─────────────────────────

def test_state_only_ignores_actions(trained_state_only):
    """
    Two problems with same states but different actions should give
    identical scores from state-only recogniser.
    """
    from gr_benchmark.core.observation import Observation, ObservationSequence
    from gr_benchmark.core.problem import GRProblem

    rec, env, goal_set = trained_state_only
    state = (2, 2)

    def _make_problem(action):
        obs_seq = ObservationSequence(
            observations=[
                Observation(state=state, action=action, next_state=None)
            ],
            true_goal=(4, 4),
        )
        return GRProblem(
            domain_name="GridNavEnv",
            initial_state=(0, 0),
            goal_set=goal_set,
            true_goal=(4, 4),
            observations=obs_seq,
        )

    r0 = rec.recognise(_make_problem(action=0))   # UP
    r1 = rec.recognise(_make_problem(action=1))   # DOWN

    for gk in r0.goal_scores:
        assert abs(r0.goal_scores[gk] - r1.goal_scores[gk]) < 1e-9, \
            f"State-only scores differ for action 0 vs 1 at goal {gk}"


# ── 5. Action-only only uses actions (ignores states) ────────────────────────

def test_action_only_ignores_states(trained_action_only):
    """
    Two problems with same actions but different states should give
    identical scores from action-only recogniser.
    """
    from gr_benchmark.core.observation import Observation, ObservationSequence
    from gr_benchmark.core.problem import GRProblem

    rec, env, goal_set = trained_action_only
    action = 1  # DOWN

    def _make_problem(state):
        obs_seq = ObservationSequence(
            observations=[
                Observation(state=state, action=action, next_state=None)
            ],
            true_goal=(4, 4),
        )
        return GRProblem(
            domain_name="GridNavEnv",
            initial_state=(0, 0),
            goal_set=goal_set,
            true_goal=(4, 4),
            observations=obs_seq,
        )

    r0 = rec.recognise(_make_problem(state=(1, 1)))
    r1 = rec.recognise(_make_problem(state=(3, 3)))

    for gk in r0.goal_scores:
        assert abs(r0.goal_scores[gk] - r1.goal_scores[gk]) < 1e-9, \
            f"Action-only scores differ for different states at goal {gk}"


# ── 6. Blocks World (dict goals) ─────────────────────────────────────────────

def test_state_only_blocks_world():
    env   = make_3block_world()
    start, true_goal, goal_set = make_standard_goals_3block()
    rec   = GRAQLStateOnlyRecogniser(env, n_episodes=300)
    rec.train(goal_set)
    gen   = ObservationGenerator(env, seed=0)
    p     = gen.generate(start, true_goal, goal_set, observability=1.0)
    r     = rec.recognise(p)
    assert isinstance(r.correct, bool)
    assert abs(sum(r.goal_scores.values()) - 1.0) < 1e-6


def test_action_only_blocks_world():
    env   = make_3block_world()
    start, true_goal, goal_set = make_standard_goals_3block()
    rec   = GRAQLActionOnlyRecogniser(env, n_episodes=300)
    rec.train(goal_set)
    gen   = ObservationGenerator(env, seed=0)
    p     = gen.generate(start, true_goal, goal_set, observability=1.0)
    r     = rec.recognise(p)
    assert isinstance(r.correct, bool)
    assert abs(sum(r.goal_scores.values()) - 1.0) < 1e-6


# ── 7. Shared Q-tables with base recogniser ───────────────────────────────────

def test_state_only_shares_training_with_base(grid_setup):
    """
    StateOnly and base GRAQL should reuse Q-tables when trained on same goals.
    Training once should avoid re-training in recognise().
    """
    from gr_benchmark.recognisers.graql1 import GRAQLRecogniser

    env, goal_set = grid_setup
    base = GRAQLRecogniser(env, measure="maxutil", n_episodes=200)
    base.train(goal_set)

    # Now create state-only with SAME Q-tables (copy)
    state_only = GRAQLStateOnlyRecogniser(env, n_episodes=200)
    state_only._q_tables = base._q_tables
    state_only._trained_goals = base._trained_goals.copy()

    gen = ObservationGenerator(env, seed=0)
    p   = gen.generate((0, 0), (4, 4), goal_set, observability=1.0)
    r   = state_only.recognise(p)

    # Should complete without re-training
    assert len(r.goal_scores) == len(goal_set)
