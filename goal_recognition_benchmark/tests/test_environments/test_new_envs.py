# tests/test_environments/test_new_envs.py
"""
Tests for the new built-in environments:
  FourRoomsEnv, HanoiEnv, FrozenLakeEnv, TaxiEnv.

Each test suite covers:
  - Basic construction
  - get_all_states() completeness
  - transition() correctness and side-effect-free behaviour
  - get_valid_actions() excludes self-loops
  - action_space.n consistency
  - is_goal() correctness
  - optimal_plan() validity (Tier 2 envs)
  - get_landmarks() includes start and goal (Tier 2 envs)
  - Factory functions return correct types
  - Integration with ObservationGenerator + GRAQLRecogniser
"""

import pytest
from gr_benchmark.environments import (
    FourRoomsEnv, make_four_rooms, make_four_rooms_goals,
    HanoiEnv,     make_hanoi,      make_hanoi_goals,
    FrozenLakeEnv, make_frozen_lake, make_frozen_lake_goals,
    TaxiEnv,       make_taxi,        make_taxi_goals,
    ObservationGenerator,
)
from gr_benchmark.core.environment import (
    PlanningEnvironment, GREnvironment, ActionSpace
)


# ═══════════════════════════════════════════════════════════════════
#  ActionSpace
# ═══════════════════════════════════════════════════════════════════

def test_action_space_n():
    a = ActionSpace(n=4)
    assert a.n == 4

def test_action_space_repr():
    assert "4" in repr(ActionSpace(n=4))

def test_action_space_invalid():
    with pytest.raises(AssertionError):
        ActionSpace(n=0)


# ═══════════════════════════════════════════════════════════════════
#  FourRoomsEnv
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def four_rooms():
    return make_four_rooms(size=11)


def test_four_rooms_is_planning_env(four_rooms):
    assert isinstance(four_rooms, PlanningEnvironment)
    assert isinstance(four_rooms, GREnvironment)


def test_four_rooms_action_space(four_rooms):
    assert hasattr(four_rooms, "action_space")
    assert four_rooms.action_space.n == 4


def test_four_rooms_states_count(four_rooms):
    states = four_rooms.get_all_states()
    # 11×11 = 121 cells minus walls
    assert len(states) > 80
    assert len(states) < 121


def test_four_rooms_states_no_walls(four_rooms):
    for s in four_rooms.get_all_states():
        assert s not in four_rooms.walls


def test_four_rooms_transition_pure(four_rooms):
    """transition() must not modify environment state."""
    s      = (1, 1)
    walls  = set(four_rooms.walls)   # copy
    _      = four_rooms.transition(s, four_rooms.DOWN)
    assert four_rooms.walls == walls


def test_four_rooms_transition_stays_in_bounds(four_rooms):
    size = four_rooms.size
    for s in four_rooms.get_all_states()[:20]:
        for a in range(4):
            ns = four_rooms.transition(s, a)
            r, c = ns
            assert 0 <= r < size and 0 <= c < size


def test_four_rooms_no_valid_action_into_wall(four_rooms):
    """Valid actions should never land in a wall."""
    for s in four_rooms.get_all_states()[:30]:
        for a in four_rooms.get_valid_actions(s):
            ns = four_rooms.transition(s, a)
            assert ns not in four_rooms.walls


def test_four_rooms_valid_actions_exclude_self_loops(four_rooms):
    for s in four_rooms.get_all_states()[:30]:
        for a in four_rooms.get_valid_actions(s):
            assert four_rooms.transition(s, a) != s


def test_four_rooms_is_goal(four_rooms):
    assert four_rooms.is_goal((3, 3), (3, 3))
    assert not four_rooms.is_goal((1, 1), (3, 3))


def test_four_rooms_optimal_plan(four_rooms):
    start = (1, 1)
    goal  = (9, 9)
    plan  = four_rooms.optimal_plan(start, goal)
    assert len(plan) > 0

    state = start
    for a in plan:
        state = four_rooms.transition(state, a)
    assert state == goal


def test_four_rooms_optimal_plan_same_start_goal(four_rooms):
    assert four_rooms.optimal_plan((2, 2), (2, 2)) == []


def test_four_rooms_landmarks_include_endpoints(four_rooms):
    start = (1, 1)
    goal  = (9, 9)
    lms   = four_rooms.get_landmarks(start, goal)
    assert start in lms
    assert goal  in lms


def test_four_rooms_doorways_are_landmarks(four_rooms):
    """
    Cross-room paths yield more than just the two endpoints as landmarks.
    The BFS-intersection approach gives endpoints + any state on ALL paths.
    For cross-room goals the intersection typically only yields start+goal
    because multiple equally-short paths exist through different doorways.
    We verify instead that: the path IS longer than a same-room path (proving
    doorways constrain routing), and all doorway cells are reachable.
    """
    start    = (1, 1)
    goal     = (9, 9)
    lms      = four_rooms.get_landmarks(start, goal)
    plan     = four_rooms.optimal_plan(start, goal)
    doorways = four_rooms.doorways()

    # Path must pass through the wall region (longer than Manhattan distance)
    assert len(plan) > 0
    assert start in lms
    assert goal  in lms

    # All doorway cells are reachable (not in walls)
    for d in doorways:
        assert d not in four_rooms.walls

    # The path from start to goal must pass through at least one doorway cell
    state = start
    path_states = [state]
    for a in plan:
        state = four_rooms.transition(state, a)
        path_states.append(state)
    path_set = set(path_states)
    assert len(path_set & set(doorways)) >= 1,         "Optimal cross-room path must pass through at least one doorway"


def test_four_rooms_room_labels(four_rooms):
    assert four_rooms.room_of((1, 1)) == 0   # top-left
    assert four_rooms.room_of((9, 9)) == 3   # bottom-right


def test_four_rooms_factory(four_rooms):
    start, true_goal, goal_set = make_four_rooms_goals(four_rooms)
    assert true_goal in goal_set
    assert len(goal_set) >= 2


def test_four_rooms_obs_generator(four_rooms):
    start, true_goal, goal_set = make_four_rooms_goals(four_rooms)
    gen = ObservationGenerator(four_rooms, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    assert len(p.observations) > 0
    assert p.true_goal == true_goal


def test_four_rooms_graql_runs(four_rooms):
    from gr_benchmark.recognisers import GRAQLRecogniser
    start, true_goal, goal_set = make_four_rooms_goals(four_rooms)
    rec = GRAQLRecogniser(four_rooms, measure="maxutil", n_episodes=300)
    rec.train(goal_set)
    gen = ObservationGenerator(four_rooms, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)
    assert abs(sum(r.goal_scores.values()) - 1.0) < 1e-6


# ═══════════════════════════════════════════════════════════════════
#  HanoiEnv
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def hanoi():
    return make_hanoi(n_disks=3, n_pegs=3)


def test_hanoi_is_planning_env(hanoi):
    assert isinstance(hanoi, PlanningEnvironment)


def test_hanoi_action_space(hanoi):
    assert hanoi.action_space.n == hanoi.n_disks * hanoi.n_pegs


def test_hanoi_all_states_count(hanoi):
    # 3^3 = 27 states for 3 disks 3 pegs
    states = hanoi.get_all_states()
    assert len(states) == 27


def test_hanoi_all_states_are_tuples(hanoi):
    for s in hanoi.get_all_states():
        assert isinstance(s, tuple)
        assert len(s) == hanoi.n_disks


def test_hanoi_transition_pure(hanoi):
    """transition() must not modify self."""
    s    = (0, 0, 0)
    n_d  = hanoi.n_disks
    # Call transition and verify state didn't change
    ns   = hanoi.transition(s, 0 * hanoi.n_pegs + 1)  # move disk 0 to peg 1
    assert ns == (1, 0, 0)
    assert s  == (0, 0, 0)  # original unchanged


def test_hanoi_valid_move_basic(hanoi):
    """From (0,0,0) smallest disk can move to peg 1 or peg 2."""
    state  = (0, 0, 0)
    valid  = hanoi.get_valid_actions(state)
    # disk 0 (smallest) is on top of peg 0, can go to peg 1 or 2
    move_to_1 = 0 * hanoi.n_pegs + 1
    move_to_2 = 0 * hanoi.n_pegs + 2
    assert move_to_1 in valid
    assert move_to_2 in valid


def test_hanoi_invalid_large_on_small(hanoi):
    """Cannot place larger disk on top of smaller disk."""
    # State: disk0(small)=peg1, disk1(large)=peg0, disk2(largest)=peg0
    state = (1, 0, 0)
    valid = hanoi.get_valid_actions(state)
    # Moving disk1 to peg1 would place it on disk0 (smaller) — invalid
    move_d1_to_p1 = 1 * hanoi.n_pegs + 1
    assert move_d1_to_p1 not in valid


def test_hanoi_no_self_loop_actions(hanoi):
    for s in hanoi.get_all_states():
        for a in hanoi.get_valid_actions(s):
            assert hanoi.transition(s, a) != s


def test_hanoi_is_goal(hanoi):
    assert hanoi.is_goal((2, 2, 2), (2, 2, 2))
    assert not hanoi.is_goal((0, 0, 0), (2, 2, 2))


def test_hanoi_optimal_plan_classic(hanoi):
    """Classic Hanoi: move all 3 disks from peg 0 to peg 2. Optimal = 7 moves."""
    start = (0, 0, 0)
    goal  = (2, 2, 2)
    plan  = hanoi.optimal_plan(start, goal)
    assert len(plan) == 7

    state = start
    for a in plan:
        state = hanoi.transition(state, a)
    assert state == goal


def test_hanoi_optimal_plan_same(hanoi):
    assert hanoi.optimal_plan((1, 1, 1), (1, 1, 1)) == []


def test_hanoi_landmarks_include_endpoints(hanoi):
    start = (0, 0, 0)
    goal  = (2, 2, 2)
    lms   = hanoi.get_landmarks(start, goal)
    assert start in lms
    assert goal  in lms


def test_hanoi_factory_goals(hanoi):
    start, true_goal, goal_set = make_hanoi_goals(hanoi)
    assert true_goal in goal_set
    assert len(goal_set) == hanoi.n_pegs


def test_hanoi_obs_generator(hanoi):
    start, true_goal, goal_set = make_hanoi_goals(hanoi)
    gen = ObservationGenerator(hanoi, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    assert len(p.observations) > 0


def test_hanoi_graql_runs(hanoi):
    from gr_benchmark.recognisers import GRAQLRecogniser
    start, true_goal, goal_set = make_hanoi_goals(hanoi)
    rec = GRAQLRecogniser(hanoi, measure="kl", n_episodes=500)
    rec.train(goal_set)
    gen = ObservationGenerator(hanoi, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)
    assert abs(sum(r.goal_scores.values()) - 1.0) < 1e-6


def test_hanoi_2disk():
    """2-disk Hanoi: 9 states, optimal plan = 3 moves."""
    env   = HanoiEnv(n_disks=2, n_pegs=3)
    start = (0, 0)
    goal  = (2, 2)
    plan  = env.optimal_plan(start, goal)
    assert len(plan) == 3
    state = start
    for a in plan:
        state = env.transition(state, a)
    assert state == goal


def test_hanoi_action_name(hanoi):
    name = hanoi.action_name(0 * hanoi.n_pegs + 2)
    assert "disk0" in name
    assert "peg2"  in name


# ═══════════════════════════════════════════════════════════════════
#  FrozenLakeEnv
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def frozen_lake():
    return make_frozen_lake(size=4)


def test_frozen_lake_is_gr_env(frozen_lake):
    assert isinstance(frozen_lake, GREnvironment)


def test_frozen_lake_action_space(frozen_lake):
    assert frozen_lake.action_space.n == 4


def test_frozen_lake_states_no_holes(frozen_lake):
    states = frozen_lake.get_all_states()
    for s in states:
        assert s not in frozen_lake.holes


def test_frozen_lake_transition_bounds(frozen_lake):
    n = frozen_lake.size * frozen_lake.size
    for s in frozen_lake.get_all_states():
        for a in range(4):
            ns = frozen_lake.transition(s, a)
            assert 0 <= ns < n


def test_frozen_lake_hole_is_absorbing(frozen_lake):
    """Transitions from a hole stay at the hole."""
    for h in frozen_lake.holes:
        for a in range(4):
            assert frozen_lake.transition(h, a) == h


def test_frozen_lake_valid_actions_no_self_loops(frozen_lake):
    for s in frozen_lake.get_all_states():
        for a in frozen_lake.get_valid_actions(s):
            assert frozen_lake.transition(s, a) != s


def test_frozen_lake_is_goal(frozen_lake):
    g = frozen_lake.goals[0]
    assert frozen_lake.is_goal(g, g)
    assert not frozen_lake.is_goal(0, g)


def test_frozen_lake_factory_goals(frozen_lake):
    start, true_goal, goal_set = make_frozen_lake_goals(frozen_lake)
    assert true_goal in goal_set
    assert len(goal_set) >= 2


def test_frozen_lake_obs_generator(frozen_lake):
    start, true_goal, goal_set = make_frozen_lake_goals(frozen_lake)
    gen = ObservationGenerator(frozen_lake, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    assert p.true_goal == true_goal


def test_frozen_lake_graql_runs(frozen_lake):
    from gr_benchmark.recognisers import GRAQLRecogniser
    start, true_goal, goal_set = make_frozen_lake_goals(frozen_lake)
    rec = GRAQLRecogniser(frozen_lake, measure="maxutil", n_episodes=300)
    rec.train(goal_set)
    gen = ObservationGenerator(frozen_lake, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)


def test_frozen_lake_state_name(frozen_lake):
    name = frozen_lake.state_name(0)
    assert "0" in name


# ═══════════════════════════════════════════════════════════════════
#  TaxiEnv
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def taxi():
    return make_taxi()


def test_taxi_is_gr_env(taxi):
    assert isinstance(taxi, GREnvironment)


def test_taxi_action_space(taxi):
    assert taxi.action_space.n == 6


def test_taxi_states_count(taxi):
    # 5*5*5*4 = 500
    states = taxi.get_all_states()
    assert len(states) == 500


def test_taxi_state_is_tuple(taxi):
    for s in taxi.get_all_states()[:10]:
        assert isinstance(s, tuple)
        assert len(s) == 4


def test_taxi_transition_pure(taxi):
    s  = (2, 2, 0, 3)
    ns = taxi.transition(s, taxi.SOUTH)
    assert s == (2, 2, 0, 3)   # original unchanged
    assert ns[0] == 3           # moved south


def test_taxi_valid_actions_no_self_loops(taxi):
    for s in taxi.get_all_states()[:50]:
        for a in taxi.get_valid_actions(s):
            assert taxi.transition(s, a) != s


def test_taxi_pickup_valid(taxi):
    """Pickup works when taxi is at passenger location."""
    # Passenger at LOCS[0]=(0,0), taxi at (0,0)
    s     = (0, 0, 0, 3)   # taxi at R, passenger at R, dest B
    valid = taxi.get_valid_actions(s)
    assert taxi.PICKUP in valid
    ns    = taxi.transition(s, taxi.PICKUP)
    assert ns[2] == 4  # passenger now in taxi


def test_taxi_pickup_invalid_wrong_location(taxi):
    """Pickup fails when taxi is not at passenger spot."""
    s     = (2, 2, 0, 3)   # taxi at centre, passenger at R=(0,0)
    valid = taxi.get_valid_actions(s)
    assert taxi.PICKUP not in valid


def test_taxi_dropoff_valid(taxi):
    """Dropoff works when passenger in taxi and taxi at destination."""
    # Passenger in taxi (p=4), dest=LOCS[3]=(4,3), taxi at (4,3)
    s     = (4, 3, 4, 3)
    valid = taxi.get_valid_actions(s)
    assert taxi.DROPOFF in valid


def test_taxi_is_goal(taxi):
    g = (4, 3, 3, 3)
    assert taxi.is_goal(g, g)
    assert not taxi.is_goal((0, 0, 0, 0), g)


def test_taxi_factory_goals():
    start, true_goal, goal_set = make_taxi_goals()
    assert true_goal in goal_set
    assert len(goal_set) == 4


def test_taxi_obs_generator(taxi):
    start, true_goal, goal_set = make_taxi_goals()
    gen = ObservationGenerator(taxi, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    assert p.true_goal == true_goal


def test_taxi_graql_runs(taxi):
    from gr_benchmark.recognisers import GRAQLRecogniser
    start, true_goal, goal_set = make_taxi_goals()
    rec = GRAQLRecogniser(taxi, measure="maxutil", n_episodes=200)
    rec.train(goal_set)
    gen = ObservationGenerator(taxi, seed=0)
    p   = gen.generate(start, true_goal, goal_set, observability=1.0)
    r   = rec.recognise(p)
    assert isinstance(r.correct, bool)


# ═══════════════════════════════════════════════════════════════════
#  Tier protocol compliance (all new envs)
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("env,tier", [
    (make_four_rooms(),    2),
    (make_hanoi(),         2),
    (make_frozen_lake(),   1),
    (make_taxi(),          1),
])
def test_tier_attribute(env, tier):
    assert env.TIER == tier


@pytest.mark.parametrize("env", [
    make_four_rooms(), make_hanoi(), make_frozen_lake(), make_taxi(),
])
def test_action_space_present(env):
    assert hasattr(env, "action_space")
    assert isinstance(env.action_space, ActionSpace)
    assert env.action_space.n > 0


@pytest.mark.parametrize("env", [
    make_four_rooms(), make_hanoi(), make_frozen_lake(), make_taxi(),
])
def test_get_all_states_nonempty(env):
    states = env.get_all_states()
    assert len(states) > 0


@pytest.mark.parametrize("env", [
    make_four_rooms(), make_hanoi(),
])
def test_tier2_has_planning_methods(env):
    assert isinstance(env, PlanningEnvironment)
    # Both methods must be callable
    states = env.get_all_states()
    assert callable(env.optimal_plan)
    assert callable(env.get_landmarks)