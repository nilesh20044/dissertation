# tests/test_environments/test_obs_generator.py

import pytest
from gr_benchmark.environments import make_open_grid, ObservationGenerator


@pytest.fixture
def env():
    return make_open_grid(5)


@pytest.fixture
def gen(env):
    return ObservationGenerator(env, seed=42)


@pytest.fixture
def goal_set():
    return [(4,4), (0,4), (4,0), (2,2)]


def test_full_observability_length(gen, goal_set):
    p = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    assert len(p.observations) == 8    # optimal plan is 8 steps


def test_partial_observability_length(gen, goal_set):
    p = gen.generate((0,0), (4,4), goal_set, observability=0.5)
    assert len(p.observations) <= 8
    assert len(p.observations) >= 1


def test_true_goal_in_goal_set(gen, goal_set):
    p = gen.generate((0,0), (4,4), goal_set, observability=1.0)
    assert p.true_goal == (4,4)
    assert (4,4) in p.goal_set


def test_noise_injection(gen, goal_set):
    p = gen.generate((0,0), (4,4), goal_set, observability=1.0, noise_rate=0.5)
    noise_count = sum(1 for o in p.observations.observations if o.is_noise)
    assert noise_count > 0


def test_no_noise_when_rate_zero(gen, goal_set):
    p = gen.generate((0,0), (4,4), goal_set, observability=1.0, noise_rate=0.0)
    noise_count = sum(1 for o in p.observations.observations if o.is_noise)
    assert noise_count == 0


def test_generate_batch_count(gen, goal_set):
    batch = gen.generate_batch((0,0), (4,4), goal_set, n_episodes=5)
    assert len(batch) == 5


def test_generate_batch_unique_episodes(gen, goal_set):
    batch = gen.generate_batch((0,0), (4,4), goal_set, n_episodes=5, observability=0.5)
    ids   = [p.problem_id for p in batch]
    assert len(set(ids)) == 5    # all unique episode IDs


def test_full_grid_dimensions(gen, goal_set):
    grid = gen.generate_full_grid((0,0), (4,4), goal_set, n_episodes=3)
    assert len(grid)             == 5    # 5 observability levels
    assert len(grid[0.1])        == 3    # 3 noise levels
    assert len(grid[0.1][0.0])   == 3    # 3 episodes


def test_invalid_true_goal_raises(gen, goal_set):
    with pytest.raises(AssertionError):
        gen.generate((0,0), (3,3), goal_set)    # (3,3) not in goal_set