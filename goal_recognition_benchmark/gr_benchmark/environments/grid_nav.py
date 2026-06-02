# gr_benchmark/environments/grid_nav.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Any
from gr_benchmark.core.environment import PlanningEnvironment


class GridNavEnv(gym.Env, PlanningEnvironment):
    """
    Grid Navigation Environment for Goal Recognition benchmarking.

    A classic domain used in Papers 1, 2, 3, and 4.
    An agent moves on an NxN grid from a start cell towards a target goal cell.
    Other cells may be walls (impassable).

    Observation space: (row, col) position of the agent
    Action space:      4 directions — UP, DOWN, LEFT, RIGHT

    Used in experiments at observability: 10%, 30%, 50%, 70%, 100%
    and noise rates: 0%, 10%, 15%
    """

    """
    Grid Navigation environment.

    Inherits both gym.Env (for Gymnasium compatibility) and
    PlanningEnvironment (for GR benchmark interface).

    Note: New environments should implement PlanningEnvironment or
    GREnvironment only, and use GymWrapper if Gymnasium is needed.
    gym.Env is kept here for backward compatibility with RL tooling.
    """

    # Action constants — easy to read in observation sequences
    UP    = 0
    DOWN  = 1
    LEFT  = 2
    RIGHT = 3
    ACTION_NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, grid_size: int = 5, walls: list[tuple] = None, render_mode: str = None):
        """
        Args:
            grid_size:   NxN grid (default 5x5)
            walls:       List of (row, col) cells that are impassable
            render_mode: "human" for terminal display, "ansi" for string
        """
        super().__init__()

        self.grid_size   = grid_size
        self.walls       = set(walls) if walls else set()
        self.render_mode = render_mode

        # Gymnasium spaces
        self.observation_space = spaces.Tuple((
            spaces.Discrete(grid_size),   # row
            spaces.Discrete(grid_size),   # col
        ))
        self.action_space = spaces.Discrete(4)

        # Set during reset()
        self.agent_pos   = None
        self.goal_pos    = None
        self.start_pos   = None
        self._step_count = 0
        self.max_steps   = grid_size * grid_size * 2  # prevent infinite loops

    # ------------------------------------------------------------------ #
    #  Gymnasium API                                                       #
    # ------------------------------------------------------------------ #

    def reset(self, *, start: tuple = None, goal: tuple = None, seed: int = None, options: dict = None):
        """
        Reset environment to a start state.

        Args:
            start: (row, col) starting position. Random if None.
            goal:  (row, col) goal position. Random if None.
            seed:  RNG seed for reproducibility.
        """
        super().reset(seed=seed)

        self.start_pos   = start if start else self._random_free_cell()
        self.goal_pos    = goal  if goal  else self._random_free_cell(exclude={self.start_pos})
        self.agent_pos   = self.start_pos
        self._step_count = 0

        return self.agent_pos, {"goal": self.goal_pos}

    def step(self, action: int):
        """
        Execute one action. Returns (new_state, reward, terminated, truncated, info).
        """
        assert self.agent_pos is not None, "Call reset() before step()"

        prev_pos          = self.agent_pos
        self.agent_pos    = self._apply_action(self.agent_pos, action)
        self._step_count += 1

        # Reward: +1 for reaching goal, 0 otherwise (matches GRAQL reward structure)
        reached_goal = (self.agent_pos == self.goal_pos)
        reward       = 1.0 if reached_goal else 0.0
        terminated   = reached_goal
        truncated    = (self._step_count >= self.max_steps)

        info = {
            "prev_pos":     prev_pos,
            "action_name":  self.ACTION_NAMES[action],
            "reached_goal": reached_goal,
        }

        return self.agent_pos, reward, terminated, truncated, info

    def render(self):
        if self.render_mode in ("human", "ansi"):
            print(self._render_ansi())

    def _render_ansi(self) -> str:
        """Render the grid as a text string."""
        rows = []
        for r in range(self.grid_size):
            row = ""
            for c in range(self.grid_size):
                cell = (r, c)
                if cell == self.agent_pos:
                    row += " A "
                elif cell == self.goal_pos:
                    row += " G "
                elif cell in self.walls:
                    row += "###"
                else:
                    row += " . "
            rows.append(row)
        border = "-" * (self.grid_size * 3)
        return "\n" + border + "\n" + "\n".join(rows) + "\n" + border

    # ------------------------------------------------------------------ #
    #  Planning utilities (used by Landmark recogniser)                   #
    # ------------------------------------------------------------------ #

    def get_all_states(self) -> list[tuple]:
        """Return every passable cell on the grid."""
        return [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in self.walls
        ]

    def get_valid_actions(self, state: tuple) -> list[int]:
        """Return actions that don't walk into a wall or off the grid."""
        return [
            a for a in range(4)
            if self._apply_action(state, a) != state  # only moves that actually move
        ]

    def transition(self, state: tuple, action: int) -> tuple:
        """Deterministic transition function T(s, a) -> s'."""
        return self._apply_action(state, action)

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal

    def manhattan_distance(self, a: tuple, b: tuple) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def optimal_plan(self, start: tuple, goal: tuple) -> list[int]:
        """
        BFS shortest path from start to goal.
        Returns list of actions. Used by ObservationGenerator to create
        gold-standard plans that are then sampled at various observability levels.
        """
        from collections import deque

        if start == goal:
            return []

        queue    = deque([(start, [])])
        visited  = {start}

        while queue:
            pos, path = queue.popleft()
            for action in range(4):
                next_pos = self._apply_action(pos, action)
                if next_pos == goal:
                    return path + [action]
                if next_pos not in visited:
                    visited.add(next_pos)
                    queue.append((next_pos, path + [action]))

        return []  # No path found (blocked by walls)

    def get_landmarks(self, start: tuple, goal: tuple) -> list[tuple]:
        """
        Compute landmarks for a goal from a start position.

        Paper-accurate: a state is a landmark iff it appears on
        ALL optimal (shortest) plans from start to goal.
        Uses strict optimal length — Definition 1, Pereira et al. 2020.
        """
        if start == goal:
            return [goal]

        optimal_len = len(self.optimal_plan(start, goal))
        if optimal_len == 0:
            return [goal]

        # DFS needs max_len = optimal_len + 1 (paths stored as state seqs)
        # Filter to exact-length paths → only strictly optimal plans
        # Definition 1, Pereira et al. 2020: landmark on ALL optimal plans
        all_paths = self._all_paths_within(start, goal, optimal_len + 1)
        all_paths = [p for p in all_paths if len(p) == optimal_len + 1]
        if not all_paths:
            return [goal]

        path_sets = [set(path) for path in all_paths]
        landmarks = path_sets[0].intersection(*path_sets[1:])
        landmarks.add(goal)
        landmarks.add(start)

        return list(landmarks)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _apply_action(self, pos: tuple, action: int) -> tuple:
        """Apply action, bouncing off walls and grid edges."""
        r, c = pos
        if   action == self.UP:    nr, nc = r - 1, c
        elif action == self.DOWN:  nr, nc = r + 1, c
        elif action == self.LEFT:  nr, nc = r,     c - 1
        elif action == self.RIGHT: nr, nc = r,     c + 1
        else:                      nr, nc = r,     c

        # Clamp to grid and check walls
        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr, nc) not in self.walls:
            return (nr, nc)
        return pos  # Bounces back — action had no effect

    def _random_free_cell(self, exclude: set = None) -> tuple:
        """Pick a random passable cell."""
        exclude   = exclude or set()
        free      = [c for c in self.get_all_states() if c not in exclude]
        idx       = self.np_random.integers(0, len(free))
        return free[idx]

    def _all_shortest_paths(self, start: tuple, goal: tuple) -> list[list[tuple]]:
        """Kept for compatibility — delegates to _all_paths_within."""
        optimal_len = len(self.optimal_plan(start, goal))
        return self._all_paths_within(start, goal, optimal_len)


    def _all_paths_within(self, start: tuple, goal: tuple, max_len: int) -> list[list[tuple]]:
        """
        Find all paths from start to goal with length <= max_len.
        Uses DFS with pruning. Caps at 500 paths for performance.
        """
        results  = []
        MAX_PATHS = 500

        def dfs(pos, path, visited):
            if len(results) >= MAX_PATHS:
                return
            if pos == goal:
                results.append(path[:])
                return
            if len(path) >= max_len:
                return
            for action in range(4):
                nxt = self._apply_action(pos, action)
                if nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt, path, visited)
                    path.pop()
                    visited.remove(nxt)

        dfs(start, [start], {start})
        return results

# ------------------------------------------------------------------ #
#  Preset maps — standard benchmark configurations                    #
# ------------------------------------------------------------------ #

def make_open_grid(size: int = 5) -> GridNavEnv:
    """Simple open grid with no walls. Easiest setting."""
    return GridNavEnv(grid_size=size)


def make_maze_grid() -> GridNavEnv:
    """
    5x5 grid with walls creating a simple maze.
    Forces longer, less obvious paths — harder for recognisers.

         0   1   2   3   4
    0  [ .   .   #   .   . ]
    1  [ .   #   #   .   . ]
    2  [ .   .   .   .   # ]
    3  [ #   #   .   #   . ]
    4  [ .   .   .   .   . ]
    """
    walls = [(0,2), (1,1), (1,2), (2,4), (3,0), (3,1), (3,3)]
    return GridNavEnv(grid_size=5, walls=walls)


def make_large_grid(size: int = 10) -> GridNavEnv:
    """Larger grid for scalability testing."""
    return GridNavEnv(grid_size=size)