# tests/test_environments/test_grid_nav.py

import pytest
from gr_benchmark.environments import make_open_grid, make_maze_grid


@pytest.fixture
def env():
    return make_open_grid(5)


def test_reset_returns_start(env):
    state, info = env.reset(start=(0,0), goal=(4,4), seed=0)
    assert state == (0, 0)
    assert info["goal"] == (4, 4)


def test_step_moves_agent(env):
    env.reset(start=(0,0), goal=(4,4), seed=0)
    state, reward, terminated, truncated, info = env.step(env.DOWN)
    assert state == (1, 0)
    assert reward == 0.0
    assert not terminated


def test_step_reaches_goal(env):
    env.reset(start=(3,4), goal=(4,4), seed=0)
    state, reward, terminated, truncated, info = env.step(env.DOWN)
    assert state == (4, 4)
    assert reward == 1.0
    assert terminated


def test_wall_blocks_movement():
    walls = [(0, 1)]
    env   = make_open_grid(5)
    env.walls = set(walls)
    env.reset(start=(0,0), goal=(4,4), seed=0)
    # Try to move right into wall — should bounce back
    state, _, _, _, _ = env.step(env.RIGHT)
    assert state == (0, 0)


def test_optimal_plan_length(env):
    plan = env.optimal_plan((0,0), (4,4))
    assert len(plan) == 8    # 4 down + 4 right on open 5x5


def test_optimal_plan_reaches_goal(env):
    start, goal = (0,0), (4,4)
    plan  = env.optimal_plan(start, goal)
    state = start
    for action in plan:
        state = env.transition(state, action)
    assert state == goal


def test_optimal_plan_same_start_goal(env):
    assert env.optimal_plan((2,2), (2,2)) == []


def test_landmarks_include_goal(env):
    lms = env.get_landmarks((0,0), (4,4))
    assert (4,4) in lms


def test_landmarks_include_start(env):
    lms = env.get_landmarks((0,0), (4,4))
    assert (0,0) in lms


def test_get_all_states_count(env):
    states = env.get_all_states()
    assert len(states) == 25    # 5x5 open grid


def test_get_valid_actions_center(env):
    actions = env.get_valid_actions((2,2))
    assert len(actions) == 4    # all 4 directions from center


def test_get_valid_actions_corner(env):
    actions = env.get_valid_actions((0,0))
    assert len(actions) == 2    # only DOWN and RIGHT from top-left


def test_maze_plan_exists():
    maze = make_maze_grid()
    plan = maze.optimal_plan((0,0), (4,4))
    assert len(plan) > 0


def test_maze_plan_valid():
    maze  = make_maze_grid()
    start, goal = (0,0), (4,4)
    plan  = maze.optimal_plan(start, goal)
    state = start
    for action in plan:
        state = maze.transition(state, action)
    assert state == goal# tests/test_environments/test_grid_nav.py

import pytest
from gr_benchmark.environments import make_open_grid, make_maze_grid


@pytest.fixture
def env():
    return make_open_grid(5)


def test_reset_returns_start(env):
    state, info = env.reset(start=(0,0), goal=(4,4), seed=0)
    assert state == (0, 0)
    assert info["goal"] == (4, 4)


def test_step_moves_agent(env):
    env.reset(start=(0,0), goal=(4,4), seed=0)
    state, reward, terminated, truncated, info = env.step(env.DOWN)
    assert state == (1, 0)
    assert reward == 0.0
    assert not terminated


def test_step_reaches_goal(env):
    env.reset(start=(3,4), goal=(4,4), seed=0)
    state, reward, terminated, truncated, info = env.step(env.DOWN)
    assert state == (4, 4)
    assert reward == 1.0
    assert terminated


def test_wall_blocks_movement():
    walls = [(0, 1)]
    env   = make_open_grid(5)
    env.walls = set(walls)
    env.reset(start=(0,0), goal=(4,4), seed=0)
    # Try to move right into wall — should bounce back
    state, _, _, _, _ = env.step(env.RIGHT)
    assert state == (0, 0)


def test_optimal_plan_length(env):
    plan = env.optimal_plan((0,0), (4,4))
    assert len(plan) == 8    # 4 down + 4 right on open 5x5


def test_optimal_plan_reaches_goal(env):
    start, goal = (0,0), (4,4)
    plan  = env.optimal_plan(start, goal)
    state = start
    for action in plan:
        state = env.transition(state, action)
    assert state == goal


def test_optimal_plan_same_start_goal(env):
    assert env.optimal_plan((2,2), (2,2)) == []


def test_landmarks_include_goal(env):
    lms = env.get_landmarks((0,0), (4,4))
    assert (4,4) in lms


def test_landmarks_include_start(env):
    lms = env.get_landmarks((0,0), (4,4))
    assert (0,0) in lms


def test_get_all_states_count(env):
    states = env.get_all_states()
    assert len(states) == 25    # 5x5 open grid


def test_get_valid_actions_center(env):
    actions = env.get_valid_actions((2,2))
    assert len(actions) == 4    # all 4 directions from center


def test_get_valid_actions_corner(env):
    actions = env.get_valid_actions((0,0))
    assert len(actions) == 2    # only DOWN and RIGHT from top-left


def test_maze_plan_exists():
    maze = make_maze_grid()
    plan = maze.optimal_plan((0,0), (4,4))
    assert len(plan) > 0


def test_maze_plan_valid():
    maze  = make_maze_grid()
    start, goal = (0,0), (4,4)
    plan  = maze.optimal_plan(start, goal)
    state = start
    for action in plan:
        state = maze.transition(state, action)
    assert state == goal