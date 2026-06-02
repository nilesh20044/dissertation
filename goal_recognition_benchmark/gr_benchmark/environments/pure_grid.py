# gr_benchmark/environments/pure_grid.py
"""
Pure Python Grid Navigation — no Gymnasium dependency.

This is the recommended pattern for new environments:
  - Implement PlanningEnvironment (or GREnvironment for model-free)
  - No gym.Env inheritance
  - Use GymWrapper if RL stepping is needed externally

This serves as a reference implementation and template.
"""

from collections import deque
from gr_benchmark.core.environment import PlanningEnvironment


class PureGridEnv(PlanningEnvironment):
    """
    Minimal grid navigation environment with no Gymnasium dependency.

    Demonstrates the clean pattern for adding new environments:
      1. Subclass PlanningEnvironment (or GREnvironment for model-free)
      2. Implement all abstract methods
      3. No gym.Env, no Gymnasium imports needed

    To add an MDP environment instead:
      1. Subclass MDPEnvironment
      2. Implement transition_prob() and reward() instead of optimal_plan()
      3. GRAQL will use model-free Q-learning automatically
    """

    UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

    def __init__(self, size: int = 5, walls: set = None):
        self.size  = size
        self.walls = walls or set()

    # ------------------------------------------------------------------ #
    #  GREnvironment interface                                             #
    # ------------------------------------------------------------------ #

    def get_all_states(self) -> list:
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.walls
        ]

    def get_valid_actions(self, state: tuple) -> list:
        valid = []
        for action in [self.UP, self.DOWN, self.LEFT, self.RIGHT]:
            if self.transition(state, action) != state:
                valid.append(action)
        return valid

    def transition(self, state: tuple, action: int) -> tuple:
        r, c   = state
        deltas = {self.UP: (-1,0), self.DOWN: (1,0),
                  self.LEFT: (0,-1), self.RIGHT: (0,1)}
        dr, dc = deltas[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.size and 0 <= nc < self.size \
                and (nr, nc) not in self.walls:
            return (nr, nc)
        return state   # bounce back

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal

    def action_name(self, action: int) -> str:
        return ["UP", "DOWN", "LEFT", "RIGHT"][action]

    # ------------------------------------------------------------------ #
    #  PlanningEnvironment interface                                       #
    # ------------------------------------------------------------------ #

    def optimal_plan(self, start: tuple, goal: tuple) -> list:
        if start == goal:
            return []
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in [self.UP, self.DOWN, self.LEFT, self.RIGHT]:
                nxt = self.transition(state, action)
                if nxt not in visited:
                    new_path = path + [action]
                    if nxt == goal:
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return []

    def get_landmarks(self, start: tuple, goal: tuple) -> list:
        optimal_len = len(self.optimal_plan(start, goal))
        if optimal_len == 0:
            return [goal]
        all_paths = self._all_paths_within(start, goal, optimal_len + 1)
        all_paths = [p for p in all_paths if len(p) == optimal_len + 1]
        if not all_paths:
            return [goal]
        path_sets = [set(p) for p in all_paths]
        landmarks = path_sets[0].intersection(*path_sets[1:])
        landmarks.add(goal)
        landmarks.add(start)
        return list(landmarks)

    def manhattan_distance(self, a: tuple, b: tuple) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _all_paths_within(self, start, goal, max_len, max_paths=500):
        results = []
        def dfs(pos, path, visited):
            if len(results) >= max_paths:
                return
            if pos == goal:
                results.append(path[:])
                return
            if len(path) >= max_len:
                return
            for action in [self.UP, self.DOWN, self.LEFT, self.RIGHT]:
                nxt = self.transition(pos, action)
                if nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt, path, visited)
                    path.pop()
                    visited.remove(nxt)
        dfs(start, [start], {start})
        return results


def make_pure_open_grid(size: int = 5) -> PureGridEnv:
    return PureGridEnv(size=size)