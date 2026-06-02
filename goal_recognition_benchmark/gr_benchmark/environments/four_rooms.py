# gr_benchmark/environments/four_rooms.py
"""
Four Rooms Grid Environment — Tier 2 (PlanningEnvironment).

Classic benchmark domain from Sutton et al. 1999.
A grid divided into 4 rooms by walls with narrow doorways.
Paths between rooms must pass through doorways, creating
natural chokepoints that are strong landmarks.

Layout (default 11×11):
  +----+----+
  | R1 | R2 |
  +--  +--  +
  | R3 | R4 |
  +----+----+

Why useful for goal recognition:
- Doorways are universal landmarks — any path to a corner goal
  must pass through specific doorways.
- Tests whether recognisers can exploit topology, not just distance.
- Landmark recognisers should significantly outperform random.
- DivPoint/ActionOnly should do poorly (many paths within a room
  are equally valid).

Paper relevance:
- Pereira et al. 2020 uses similar structured domains.
- Direct comparison with open grid shows effect of topology.
"""

from collections import deque
from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace


class FourRoomsEnv(PlanningEnvironment):
    TIER = 2
    """
    Four-room grid with doorways between rooms.

    State:  (row, col) — integer tuple
    Goals:  (row, col) — same format
    Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT

    Default size: 11×11.
    Rooms are separated at the midpoints with single-cell doorways.
    """

    UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

    def __init__(self, size: int = 11):
        assert size >= 7 and size % 2 == 1, \
            "FourRoomsEnv requires odd size >= 7 (e.g. 11, 13)"
        self.size         = size
        self.mid          = size // 2
        self.walls        = self._build_walls()
        self.action_space = ActionSpace(n=4)

    # ── Wall construction ─────────────────────────────────────────────

    def _build_walls(self) -> set:
        """
        Build the wall set for a classic four-rooms layout.

        Horizontal wall: row = mid, all cols except doorways at
            col = mid // 2  and  col = mid + mid // 2 + 1
        Vertical wall: col = mid, all rows except doorways at
            row = mid // 2 + 1  and  row = mid + mid // 2
        """
        walls = set()
        mid   = self.mid
        size  = self.size

        # Horizontal wall (row mid, with 2 doors)
        door_h1 = mid // 2          # door in left half
        door_h2 = mid + mid // 2    # door in right half
        for c in range(size):
            if c != door_h1 and c != door_h2:
                walls.add((mid, c))

        # Vertical wall (col mid, with 2 doors)
        door_v1 = mid // 2 + 1     # door in top half
        door_v2 = mid + mid // 2   # door in bottom half
        for r in range(size):
            if r != door_v1 and r != door_v2:
                walls.add((r, mid))

        return walls

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.walls
        ]

    def get_valid_actions(self, state: tuple) -> list:
        return [
            a for a in (self.UP, self.DOWN, self.LEFT, self.RIGHT)
            if self.transition(state, a) != state
        ]

    def transition(self, state: tuple, action: int) -> tuple:
        r, c = state
        deltas = {self.UP: (-1, 0), self.DOWN: (1, 0),
                  self.LEFT: (0, -1), self.RIGHT: (0, 1)}
        dr, dc = deltas[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.size and 0 <= nc < self.size \
                and (nr, nc) not in self.walls:
            return (nr, nc)
        return state

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal

    def action_name(self, action: int) -> str:
        return ["UP", "DOWN", "LEFT", "RIGHT"][action]

    # ── PlanningEnvironment ───────────────────────────────────────────

    def optimal_plan(self, start: tuple, goal: tuple) -> list:
        if start == goal:
            return []
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            pos, path = queue.popleft()
            for a in (self.UP, self.DOWN, self.LEFT, self.RIGHT):
                nxt = self.transition(pos, a)
                if nxt == pos or nxt in visited:
                    continue
                new_path = path + [a]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def get_landmarks(self, start: tuple, goal: tuple) -> list:
        """
        BFS-intersection landmark extraction.
        Finds states on ALL shortest paths.
        Doorways are strong landmarks for cross-room goals.
        """
        opt_len = len(self.optimal_plan(start, goal))
        if opt_len == 0:
            return [start, goal]

        # +1 because DFS stores state sequences (opt_len actions = opt_len+1 states)
        # Filter to exactly optimal-length paths — Definition 1, Pereira et al. 2020
        paths = self._all_paths_within(start, goal, opt_len + 1)
        paths = [p for p in paths if len(p) == opt_len + 1]
        if not paths:
            return [start, goal]

        sets      = [set(p) for p in paths]
        landmarks = sets[0].intersection(*sets[1:])
        landmarks.update({start, goal})
        return list(landmarks)

    # ── Helpers ───────────────────────────────────────────────────────

    def _all_paths_within(self, start, goal, max_len, max_paths=300):
        results = []

        def dfs(pos, path, visited):
            if len(results) >= max_paths:
                return
            if pos == goal:
                results.append(list(path))
                return
            if len(path) >= max_len:
                return
            for a in (self.UP, self.DOWN, self.LEFT, self.RIGHT):
                nxt = self.transition(pos, a)
                if nxt != pos and nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt, path, visited)
                    path.pop()
                    visited.remove(nxt)

        dfs(start, [start], {start})
        return results

    def room_of(self, state: tuple) -> int:
        """Return room number (0-3) for a state. Useful for analysis."""
        r, c = state
        mid  = self.mid
        if r < mid and c < mid:  return 0   # top-left
        if r < mid and c > mid:  return 1   # top-right
        if r > mid and c < mid:  return 2   # bottom-left
        return 3                             # bottom-right

    def doorways(self) -> list:
        """Return all doorway cells (wall openings)."""
        mid   = self.mid
        dh1   = mid // 2
        dh2   = mid + mid // 2
        dv1   = mid // 2 + 1
        dv2   = mid + mid // 2
        return [(mid, dh1), (mid, dh2), (dv1, mid), (dv2, mid)]


# ── Factory functions ─────────────────────────────────────────────────────────

def make_four_rooms(size: int = 11) -> FourRoomsEnv:
    """Standard four-rooms environment."""
    return FourRoomsEnv(size=size)


def make_four_rooms_goals(env: FourRoomsEnv) -> tuple:
    """
    Standard goal set: one goal in each room corner.
    Returns (start, true_goal, goal_set).
    """
    mid  = env.mid
    size = env.size

    # One goal deep in each room (away from walls)
    margin = 2
    goal_set = [
        (margin,        margin),         # room 0: top-left
        (margin,        size - margin - 1),  # room 1: top-right
        (size - margin - 1, margin),     # room 2: bottom-left
        (size - margin - 1, size - margin - 1),  # room 3: bottom-right
    ]
    # Remove any that land on walls
    goal_set = [g for g in goal_set if g not in env.walls]

    start     = (mid - 1, mid - 1)   # top-left quadrant, near centre
    true_goal = goal_set[3]           # bottom-right corner
    return start, true_goal, goal_set