# gr_benchmark/environments/__init__.py

from .grid_nav      import GridNavEnv, make_open_grid, make_maze_grid
from .blocks_world  import (BlocksWorldEnv, make_3block_world,
                            make_4block_world, make_standard_goals_3block)
from .pure_grid     import PureGridEnv, make_pure_open_grid
from .obs_generator import ObservationGenerator

# Tier 2 planning environments (BFS landmarks)
from .hanoi      import HanoiEnv, make_hanoi, make_hanoi_goals
from .four_rooms import FourRoomsEnv, make_four_rooms, make_four_rooms_goals

# Tier 1 gym-style environments (no planner needed)
from .gym_envs import (FrozenLakeEnv, TaxiEnv,
                       make_frozen_lake, make_frozen_lake_goals,
                       make_taxi, make_taxi_goals)

# Planning env → GRAQL adapter
from .planning_env_adapter import PlanningEnvGRAQLAdapter

# PDDL environment (requires: pip install pyperplan)
try:
    from .pddl_environment import (
        PDDLEnvironment,
        load_pddl_problem,
        load_domain_dir,
        simulate_observations,
    )
    PDDL_AVAILABLE = True
except ImportError:
    PDDL_AVAILABLE = False

# PDDLGym environment (requires: pip install pddlgym)
try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from .pddlgym_bridge import (
            PDDLGymBridge,
            make_pddlgym_env,
            make_pddlgym_blocks,
            make_pddlgym_depot,
            list_pddlgym_envs,
        )
    PDDLGYM_AVAILABLE = True
except (ImportError, Exception):
    PDDLGYM_AVAILABLE = False

__all__ = [
    # Grid Navigation (Tier 2)
    "GridNavEnv", "make_open_grid", "make_maze_grid",
    # Blocks World (Tier 2)
    "BlocksWorldEnv", "make_3block_world", "make_4block_world",
    "make_standard_goals_3block",
    # Pure Python Grid (Tier 2, no gymnasium)
    "PureGridEnv", "make_pure_open_grid",
    # Hanoi (Tier 2)
    "HanoiEnv", "make_hanoi", "make_hanoi_goals",
    # Four Rooms (Tier 2)
    "FourRoomsEnv", "make_four_rooms", "make_four_rooms_goals",
    # Gym-style Tier 1
    "FrozenLakeEnv", "TaxiEnv",
    "make_frozen_lake", "make_frozen_lake_goals",
    "make_taxi", "make_taxi_goals",
    # GRAQL adapter for planning environments
    "PlanningEnvGRAQLAdapter",
    # Observation generation
    "ObservationGenerator",
    # Availability flags
    "PDDL_AVAILABLE", "PDDLGYM_AVAILABLE",
]

if PDDL_AVAILABLE:
    __all__ += [
        "PDDLEnvironment", "load_pddl_problem",
        "load_domain_dir", "simulate_observations",
    ]

if PDDLGYM_AVAILABLE:
    __all__ += [
        "PDDLGymBridge", "make_pddlgym_env",
        "make_pddlgym_blocks", "make_pddlgym_depot",
        "list_pddlgym_envs",
    ]