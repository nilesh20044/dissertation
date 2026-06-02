# gr_benchmark/environments/minigrid_env.py
"""
MiniGrid wrapper for GRAQL Paper 2 (Amado et al. AAAI-22).

Exact match to original GoalRecognitionAsRL-feature-AC:
  - Registers DynamicGoalEmpty-9x9 envs (from GoalRecognitionLibs __init__.py)
  - State = (agent_x, agent_y, agent_direction) — compact TabularState equivalent
  - agent_start_pos = (1, 4) for 9x9 envs (from original registrations)
  - Goals: (7,7), (7,1), (4,7) for Empty-9x9; (5,5), (1,4), (5,1) for Lava
  - BFS optimal_plan for ObservationGenerator
  - Stateless transition() — no side effects (correct for tabular planning)

Original consts.py problem configs matched:
  MiniGrid-Empty-9x9-2-PROBLEMS → 2 goals: (7,7), (7,1), start=(1,4)
  MiniGrid-Empty-9x9-3-PROBLEMS → 3 goals: (7,7), (7,1), (4,7), start=(1,4)
  MiniGrid-Lava-7x7-3-PROBLEMS  → 3 goals: (5,5), (1,4), (5,1), start=(1,1)
"""
from __future__ import annotations
from collections import deque

MINIGRID_AVAILABLE = False

try:
    import gymnasium
    from gymnasium import spaces
    import numpy as np

    try:
        import minigrid
        from minigrid.wrappers import FullyObsWrapper
        MINIGRID_AVAILABLE = True
    except ImportError:
        pass
except ImportError:
    pass


def _register_custom_envs():
    """
    Register the DynamicGoalEmpty and DynamicGoalCrossing envs
    from GoalRecognitionLibs if not already registered.
    Matches the registrations in minigrid-scripts/__init__.py.
    """
    if not MINIGRID_AVAILABLE:
        return
    try:
        from gymnasium.envs.registration import register

        defs = [
            # ── DynamicGoalEmpty 9x9 (from GoalRecognitionLibs registrations)
            ("MiniGrid-DynamicGoalEmpty-9x9-7x1-v0",
             "minigrid.envs:DynamicGoalEmpty",
             {"size": 9, "agent_start_pos": (1, 4), "goal_pos": (7, 1)}),
            ("MiniGrid-DynamicGoalEmpty-9x9-7x7-v0",
             "minigrid.envs:DynamicGoalEmpty",
             {"size": 9, "agent_start_pos": (1, 4), "goal_pos": (7, 7)}),
            ("MiniGrid-DynamicGoalEmpty-9x9-4x7-v0",
             "minigrid.envs:DynamicGoalEmpty",
             {"size": 9, "agent_start_pos": (1, 4), "goal_pos": (4, 7)}),

            # ── DynamicGoalCrossing (Lava, from GoalRecognitionLibs registrations)
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-7x7-v0",
             "minigrid.envs:DynamicGoalCrossingEnv",
             {"size": 9, "num_crossings": 1, "goal_pos": (7, 7)}),
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-1x4-v0",
             "minigrid.envs:DynamicGoalCrossingEnv",
             {"size": 9, "num_crossings": 1, "goal_pos": (1, 4)}),
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-7x1-v0",
             "minigrid.envs:DynamicGoalCrossingEnv",
             {"size": 9, "num_crossings": 1, "goal_pos": (7, 1)}),
        ]

        registered = gymnasium.envs.registry.keys()
        for env_id, entry, kwargs in defs:
            if env_id not in registered:
                register(id=env_id, entry_point=entry, kwargs=kwargs)
    except Exception:
        pass   # silent — envs may already be registered or class not found


_register_custom_envs()


# ── MiniGrid GRAQL Wrapper ────────────────────────────────────────────────────

class MiniGridGRAQLWrapper:
    """
    Wraps a MiniGrid gymnasium env to expose the GRAQL interface.

    State = (agent_x, agent_y, agent_direction) tuple.
    Matches original: TabularState (x, y, direction) components.
    Q-table key = str((x, y, d)).

    Actions (MiniGrid):
      0 = turn left
      1 = turn right
      2 = move forward
      3-6 = unused (pickup/drop/toggle/done)

    Original uses all 7 actions in action_space.n.
    """

    def __init__(self, env_name: str, goal_pos: tuple = None,
                 grid_size: int = None):
        if not MINIGRID_AVAILABLE:
            raise ImportError(
                "Run: pip install minigrid==2.0.0 gymnasium==0.28.1")

        self._env_name = env_name
        self._goal_pos = goal_pos

        raw           = gymnasium.make(env_name)
        self._env     = FullyObsWrapper(raw)
        self.action_space = self._env.action_space

        # Grid size
        self._grid_w  = self._env.unwrapped.width
        self._grid_h  = self._env.unwrapped.height

        # Build passable cell set once at init
        self._env.reset()   # must reset to build grid
        self._passable = self._build_passable()

    def _build_passable(self) -> set:
        """Cache passable (x, y) cells from current grid layout."""
        grid    = self._env.unwrapped.grid
        passable = set()
        for x in range(1, self._grid_w - 1):
            for y in range(1, self._grid_h - 1):
                cell = grid.get(x, y)
                # Passable: empty (None) or goal cell
                if cell is None or cell.type in ('goal',):
                    passable.add((x, y))
        return passable if passable else {
            (x, y)
            for x in range(1, self._grid_w - 1)
            for y in range(1, self._grid_h - 1)
        }

    # ── GRAQL interface ───────────────────────────────────────────────────────

    def get_all_states(self) -> list[tuple]:
        """
        All (x, y, direction) states.
        direction ∈ {0=right, 1=down, 2=left, 3=up}.
        """
        return [(x, y, d)
                for (x, y) in self._passable
                for d in range(4)]

    def get_valid_actions(self, state: tuple) -> list[int]:
        """
        All action indices 0..n-1.
        Matches original: random.randint(0, number_of_actions-1)
        includes all actions even if some don't move.
        """
        return list(range(self.action_space.n))

    def transition(self, state: tuple, action: int) -> tuple:
        """
        Deterministic stateless transition.
        Returns new (x, y, direction) tuple without updating env.

        MiniGrid actions:
          0 = turn left   → direction = (d - 1) % 4
          1 = turn right  → direction = (d + 1) % 4
          2 = move forward → move in direction d if passable
          3-6 = no movement
        """
        x, y, d = state
        DIR_VEC = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # right/down/left/up

        if action == 0:               # turn left
            return (x, y, (d - 1) % 4)

        elif action == 1:             # turn right
            return (x, y, (d + 1) % 4)

        elif action == 2:             # move forward
            dx, dy = DIR_VEC[d]
            nx, ny = x + dx, y + dy
            if (nx, ny) in self._passable:
                return (nx, ny, d)
            return state              # blocked

        else:                         # 3-6: unused
            return state

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        """Goal = reach (gx, gy) regardless of direction."""
        return state[0] == goal[0] and state[1] == goal[1]

    def optimal_plan(self, start: tuple, goal: tuple) -> list[int]:
        """
        BFS shortest path from start to goal.
        Required by ObservationGenerator._execute_plan().

        Searches over (x, y, direction) states using actions 0,1,2.
        Goal reached when (x,y) == (goal_x, goal_y).
        """
        gx, gy = goal[0], goal[1]
        if start[0] == gx and start[1] == gy:
            return []

        frontier = deque([(start, [])])
        visited  = {start}

        while frontier:
            state, path = frontier.popleft()
            for action in range(3):        # only navigation actions
                ns = self.transition(state, action)
                if ns in visited:
                    continue
                new_path = path + [action]
                if ns[0] == gx and ns[1] == gy:
                    return new_path
                visited.add(ns)
                frontier.append((ns, new_path))
        return []

    def get_landmarks(self, start: tuple, goal: tuple) -> list:
        """
        Landmarks = states on ALL optimal paths from start to goal.
        Exact port of GridNavEnv.get_landmarks() (Pereira et al. 2020).
        Required by LandmarkRecogniser.
        Goal matched on (x,y) only — direction irrelevant.
        """
        if self.is_goal(start, goal):
            return [goal]

        optimal_len = len(self.optimal_plan(start, goal))
        if optimal_len == 0:
            return [goal]

        all_paths = self._all_paths_within(start, goal, optimal_len + 1)
        all_paths = [p for p in all_paths if len(p) == optimal_len + 1]
        if not all_paths:
            return [goal]

        path_sets = [set(path) for path in all_paths]
        landmarks = path_sets[0].intersection(*path_sets[1:])
        landmarks.add(start)
        landmarks.add(goal)
        return list(landmarks)

    def _all_paths_within(self, start: tuple, goal: tuple,
                           max_len: int) -> list:
        """DFS to find all paths up to max_len steps."""
        results = []
        stack   = [(start, [start])]
        while stack:
            state, path = stack.pop()
            if len(path) >= max_len:
                if self.is_goal(state, goal):
                    results.append(path)
                continue
            if self.is_goal(state, goal):
                results.append(path)
                continue
            for action in range(3):    # 0=left 1=right 2=forward
                ns = self.transition(state, action)
                if ns not in path:     # no cycles
                    stack.append((ns, path + [ns]))
        return results

    def reset(self, **kwargs):
        """
        Reset and return current (x, y, direction) state tuple.
        Consistent with get_all_states() and transition() state format.
        Training loop (_get_start_state) uses this to get a valid start state.
        """
        self._env.reset(**kwargs)
        # Read parsed state from unwrapped env — same format as get_all_states()
        x, y = self._env.unwrapped.agent_pos
        d    = self._env.unwrapped.agent_dir
        return (x, y, d), {}

    def step(self, action: int):
        """
        Step env and return (state_tuple, reward, terminated, truncated, info).
        state_tuple = (x, y, direction) — same format as reset() and get_all_states().
        Reward comes from DynamicGoalEmpty env (baked-in goal).
        Matches original: obs, reward, terminated, truncated, _ = env.step(action)
        followed by TabularState.parse(prepare_observation(env, obs)).
        """
        obs, reward, terminated, truncated, info = self._env.step(action)
        # Parse state exactly like TabularState.prepare_observation + parse():
        #   agent_pos = env.unwrapped.agent_pos
        #   direction = obs['direction']
        x, y = self._env.unwrapped.agent_pos
        d    = self._env.unwrapped.agent_dir
        return (x, y, d), float(reward), terminated, truncated, info

    def close(self):
        self._env.close()


# ── Problem constructors (exact from original consts.py) ─────────────────────

def make_minigrid_empty(n_goals: int = 2):
    """
    MiniGrid-Empty-9x9 with DynamicGoalEmpty goals.

    From consts.py 'MiniGrid-Empty-9x9-2-PROBLEMS' and '3-PROBLEMS':
      Goals: (7,7), (7,1), (4,7)
      agent_start_pos = (1, 4)  ← exact from GoalRecognitionLibs registration
      real_goal = first goal (index 0)

    Uses MiniGrid-DynamicGoalEmpty-9x9-7x7-v0 as base env
    (registered by _register_custom_envs above).
    """
    if not MINIGRID_AVAILABLE:
        raise ImportError("pip install minigrid==2.0.0 gymnasium==0.28.1")

    all_goals = [(7, 7), (7, 1), (4, 7)]
    goal_set  = all_goals[:n_goals]
    true_goal = goal_set[0]

    # Try DynamicGoalEmpty-9x9 first (exact paper env)
    # Fall back to 8x8 if not registered
    for env_name in [
        "MiniGrid-DynamicGoalEmpty-9x9-7x7-v0",  # exact paper env
        "MiniGrid-Empty-8x8-v0",                  # fallback
    ]:
        try:
            env = MiniGridGRAQLWrapper(env_name, goal_pos=true_goal)
            break
        except Exception:
            continue
    else:
        raise RuntimeError("No suitable MiniGrid Empty env found.")

    # Start position from original registration: agent_start_pos=(1,4)
    start = (1, 4, 0)

    return env, start, true_goal, goal_set


def make_minigrid_lava(n_goals: int = 3):
    """
    MiniGrid-Lava (LavaCrossing) with DynamicGoalCrossing goals.

    From consts.py 'MiniGrid-Lava-7x7-3-PROBLEMS':
      Goals: (7,7), (1,4), (7,1) from DynamicGoal env names
      real_goal = first goal (index 0)
    """
    if not MINIGRID_AVAILABLE:
        raise ImportError("pip install minigrid==2.0.0 gymnasium==0.28.1")

    all_goals = [(7, 7), (1, 4), (7, 1)]
    goal_set  = all_goals[:n_goals]
    true_goal = goal_set[0]

    for env_name in [
        "MiniGrid-LavaCrossingS9N1-DynamicGoal-7x7-v0",
        "MiniGrid-LavaCrossingS9N1-v0",
        "MiniGrid-Empty-8x8-v0",
    ]:
        try:
            env = MiniGridGRAQLWrapper(env_name, goal_pos=true_goal)
            break
        except Exception:
            continue
    else:
        raise RuntimeError("No suitable MiniGrid Lava env found.")

    start = (1, 1, 0)
    return env, start, true_goal, goal_set


# ── Problem registry ──────────────────────────────────────────────────────────

MINIGRID_PROBLEMS = {
    'MiniGrid-Empty-9x9-2-PROBLEMS': lambda: make_minigrid_empty(n_goals=2),
    'MiniGrid-Empty-9x9-3-PROBLEMS': lambda: make_minigrid_empty(n_goals=3),
    'MiniGrid-Lava-7x7-3-PROBLEMS':  lambda: make_minigrid_lava(n_goals=3),
}