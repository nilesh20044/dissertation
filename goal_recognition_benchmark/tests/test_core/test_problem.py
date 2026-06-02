# tests/test_core/test_problem.py

import pytest
from gr_benchmark.core.observation import Observation, ObservationSequence
from gr_benchmark.core.problem import GRProblem


def _make_seq(obs_list, true_goal, observability=1.0, noise_rate=0.0):
    return ObservationSequence(
        observations=obs_list,
        true_goal=true_goal,
        observability=observability,
        noise_rate=noise_rate,
    )


def test_grproblem_basic():
    obs = _make_seq(
        [Observation(state=(0,0), action=1, next_state=(1,0))],
        true_goal=(4,4),
        observability=1.0,
    )
    p = GRProblem(
        domain_name   = "test",
        initial_state = (0,0),
        goal_set      = [(4,4), (0,4), (4,0)],
        true_goal     = (4,4),
        observations  = obs,
    )
    assert p.num_goals()    == 3
    assert p.observability() == 1.0
    assert p.noise_rate()    == 0.0


def test_grproblem_repr():
    obs = _make_seq([], true_goal=(4,4))
    p   = GRProblem(
        domain_name="grid", initial_state=(0,0),
        goal_set=[(4,4),(0,4)], true_goal=(4,4), observations=obs
    )
    r = repr(p)
    assert "grid" in r
    assert "goals=2" in r


def test_grproblem_partial_observability():
    obs = _make_seq([], true_goal=(4,4), observability=0.3, noise_rate=0.1)
    p   = GRProblem(
        domain_name="grid", initial_state=(0,0),
        goal_set=[(4,4)], true_goal=(4,4), observations=obs
    )
    assert abs(p.observability() - 0.3) < 1e-9
    assert abs(p.noise_rate()    - 0.1) < 1e-9


def test_grproblem_dict_goals():
    """GRProblem must work with dict goals (Blocks World)."""
    goals = [
        {"A": "B", "B": "table"},
        {"A": "table", "B": "A"},
    ]
    obs = _make_seq([], true_goal=goals[0])
    p   = GRProblem(
        domain_name="blocks", initial_state={"A": "table", "B": "table"},
        goal_set=goals, true_goal=goals[0], observations=obs
    )
    assert p.num_goals() == 2# tests/test_core/test_problem.py

import pytest
from gr_benchmark.core.observation import Observation, ObservationSequence
from gr_benchmark.core.problem import GRProblem


def _make_seq(obs_list, true_goal, observability=1.0, noise_rate=0.0):
    return ObservationSequence(
        observations=obs_list,
        true_goal=true_goal,
        observability=observability,
        noise_rate=noise_rate,
    )


def test_grproblem_basic():
    obs = _make_seq(
        [Observation(state=(0,0), action=1, next_state=(1,0))],
        true_goal=(4,4),
        observability=1.0,
    )
    p = GRProblem(
        domain_name   = "test",
        initial_state = (0,0),
        goal_set      = [(4,4), (0,4), (4,0)],
        true_goal     = (4,4),
        observations  = obs,
    )
    assert p.num_goals()    == 3
    assert p.observability() == 1.0
    assert p.noise_rate()    == 0.0


def test_grproblem_repr():
    obs = _make_seq([], true_goal=(4,4))
    p   = GRProblem(
        domain_name="grid", initial_state=(0,0),
        goal_set=[(4,4),(0,4)], true_goal=(4,4), observations=obs
    )
    r = repr(p)
    assert "grid" in r
    assert "goals=2" in r


def test_grproblem_partial_observability():
    obs = _make_seq([], true_goal=(4,4), observability=0.3, noise_rate=0.1)
    p   = GRProblem(
        domain_name="grid", initial_state=(0,0),
        goal_set=[(4,4)], true_goal=(4,4), observations=obs
    )
    assert abs(p.observability() - 0.3) < 1e-9
    assert abs(p.noise_rate()    - 0.1) < 1e-9


def test_grproblem_dict_goals():
    """GRProblem must work with dict goals (Blocks World)."""
    goals = [
        {"A": "B", "B": "table"},
        {"A": "table", "B": "A"},
    ]
    obs = _make_seq([], true_goal=goals[0])
    p   = GRProblem(
        domain_name="blocks", initial_state={"A": "table", "B": "table"},
        goal_set=goals, true_goal=goals[0], observations=obs
    )
    assert p.num_goals() == 2