# gr_benchmark/environments/gym_envs.py
"""
Gymnasium environment wrappers — Tier 1 (GREnvironment).

Wraps standard Gymnasium environments into the GR benchmark protocol.
These give industry users immediate access to well-known RL benchmarks
without any extra setup beyond `pip install gymnasium`.

Environments provided
---------------------
FrozenLakeEnv (4×4 and 8×8)
  A frozen lake grid where some cells are holes (terminal failure).
  Deterministic version used (is_slippery=False).
  4×4: 16 states, 4 actions, 3 goals (corners excluding start).
  Why useful: sparse rewards, dangerous states — tests whether
  recognisers can distinguish safe vs. risky goal-seeking paths.

TaxiEnv
  A 5×5 grid where a taxi must pick up a passenger and drop them off.
  State encodes: (taxi_row, taxi_col, passenger_loc, destination).
  6 actions: N, S, E, W, pickup, dropoff.
  500 states, fully deterministic.
  Why useful: multi-step structured goals, richer action vocabulary.
  Classic benchmark from Dietterich 2000.

Note on determinism
-------------------
Both environments are wrapped with is_slippery=False / deterministic=True.
Goal recognition requires deterministic transitions — stochastic envs
would make the training reward signal meaningless.
"""

from collections import deque
from gr_benchmark.core.environment import GREnvironment, ActionSpace


class FrozenLakeEnv(GREnvironment):
    TIER = 1
    """
    Deterministic FrozenLake wrapped as a GREnvironment (Tier 1).

    State:   integer (cell index, row-major: 0 = top-left)
    Goal:    integer (cell index)
    Actions: 0=LEFT, 1=DOWN, 2=RIGHT, 3=UP

    Holes are terminal states — transitions from a hole stay at the hole.
    The goal (bottom-right cell by default) is absorbing.

    Map key: S=start, F=frozen, H=hole, G=goal
    4×4 default:
      SFFF
      FHFH
      FFFH
      HFFG
    """

    LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3

    # Transition table: delta[action] = (dr, dc)
    _DELTAS = {LEFT: (0, -1), DOWN: (1, 0), RIGHT: (0, 1), UP: (-1, 0)}

    # Standard maps (matches Gymnasium defaults)
    MAPS = {
        4: ["SFFF", "FHFH", "FFFH", "HFFG"],
        8: ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF",
            "FFFFFHFF", "FFFHFFFF", "FHHFFFHF",
            "FHFFHFHF", "FFFHFFFG"],
    }

    def __init__(self, size: int = 4, desc: list = None):
        assert size in (4, 8) or desc is not None, \
            "Use size=4 or size=8, or provide a custom desc list"
        self.desc         = desc or self.MAPS[size]
        self.size         = len(self.desc)
        self.holes        = self._find_cells("H")
        self.goals        = self._find_cells("G")
        self.start        = self._find_cells("S")[0]
        self.action_space = ActionSpace(n=4)

    def _find_cells(self, char: str) -> list:
        result = []
        for r, row in enumerate(self.desc):
            for c, cell in enumerate(row):
                if cell == char:
                    result.append(r * self.size + c)
        return result

    def _rc(self, state: int):
        return divmod(state, self.size)

    def _state(self, r: int, c: int) -> int:
        return r * self.size + c

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        """All non-hole cells (holes are absorbing — no meaningful plan from them)."""
        n = self.size * self.size
        return [s for s in range(n) if s not in self.holes]

    def get_valid_actions(self, state: int) -> list:
        if state in self.holes:
            return []
        return [a for a in (self.LEFT, self.DOWN, self.RIGHT, self.UP)
                if self.transition(state, a) != state]

    def transition(self, state: int, action: int) -> int:
        if state in self.holes:
            return state   # absorbing
        r, c   = self._rc(state)
        dr, dc = self._DELTAS[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.size and 0 <= nc < self.size:
            return self._state(nr, nc)
        return state   # bounce at boundary

    def is_goal(self, state: int, goal: int) -> bool:
        return state == goal

    def action_name(self, action: int) -> str:
        return ["LEFT", "DOWN", "RIGHT", "UP"][action]

    def state_name(self, state: int) -> str:
        r, c = self._rc(state)
        return f"({r},{c})"


    def optimal_plan(self, start: int, goal: int) -> list:
        """BFS shortest action sequence. Needed by ObservationGenerator."""
        if start == goal:
            return []
        from collections import deque
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in range(4):
                nxt = self.transition(state, action)
                if nxt in visited or nxt in self.holes:
                    continue
                new_path = path + [action]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def is_hole(self, state: int) -> bool:
        return state in self.holes


class TaxiEnv(GREnvironment):
    TIER = 1
    """
    Deterministic Taxi-v3 wrapped as a GREnvironment (Tier 1).

    State: (taxi_row, taxi_col, passenger_loc, destination) as a tuple.
           passenger_loc: 0-3 = one of 4 pickup spots, 4 = in taxi.
           destination:   0-3 = one of 4 drop-off spots.

    Actions: 0=SOUTH, 1=NORTH, 2=EAST, 3=WEST, 4=PICKUP, 5=DROPOFF
    action_space.n = 6

    Pickup spots (standard): R=(0,0), G=(0,4), Y=(4,0), B=(4,3)
    5×5 grid with internal wall segments.

    Goal for recognition: (taxi_r, taxi_c, 4, dest) where passenger
    is in taxi and taxi is heading to destination dest.
    """

    SOUTH, NORTH, EAST, WEST, PICKUP, DROPOFF = 0, 1, 2, 3, 4, 5

    # Standard Taxi map walls (from Gymnasium Taxi-v3)
    # Internal walls block certain transitions
    _WALLS = {
        # (row, col, direction) → blocked if True
        (0, 1, EAST): True, (0, 2, WEST): True,
        (1, 1, EAST): True, (1, 2, WEST): True,
        (3, 0, EAST): True, (3, 1, WEST): True,
        (4, 0, EAST): True, (4, 1, WEST): True,
        (3, 2, EAST): True, (3, 3, WEST): True,
        (4, 2, EAST): True, (4, 3, WEST): True,
    }

    # Fixed pickup/dropoff locations
    LOCS = [(0, 0), (0, 4), (4, 0), (4, 3)]  # R, G, Y, B

    def __init__(self):
        self.grid_size    = 5
        self.action_space = ActionSpace(n=6)

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        """
        All valid (taxi_r, taxi_c, pass_loc, dest) tuples.
        pass_loc: 0-3 = at pickup spot, 4 = in taxi.
        dest: 0-3.
        """
        states = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                for p in range(5):      # 4 spots + in-taxi
                    for d in range(4):  # 4 destinations
                        states.append((r, c, p, d))
        return states

    def get_valid_actions(self, state: tuple) -> list:
        return [a for a in range(6)
                if self.transition(state, a) != state]

    def transition(self, state: tuple, action: int) -> tuple:
        r, c, p, d = state

        if action == self.SOUTH:
            nr = min(r + 1, self.grid_size - 1)
            if not self._WALLS.get((r, c, self.SOUTH), False) and \
               not self._WALLS.get((nr, c, self.NORTH), False):
                return (nr, c, p, d)
            return state

        if action == self.NORTH:
            nr = max(r - 1, 0)
            if not self._WALLS.get((r, c, self.NORTH), False) and \
               not self._WALLS.get((nr, c, self.SOUTH), False):
                return (nr, c, p, d)
            return state

        if action == self.EAST:
            nc = min(c + 1, self.grid_size - 1)
            if not self._WALLS.get((r, c, self.EAST), False):
                return (r, nc, p, d)
            return state

        if action == self.WEST:
            nc = max(c - 1, 0)
            if not self._WALLS.get((r, c, self.WEST), False):
                return (r, nc, p, d)
            return state

        if action == self.PICKUP:
            # Valid if passenger at a known spot and taxi is there
            if p < 4 and (r, c) == self.LOCS[p]:
                return (r, c, 4, d)   # passenger now in taxi
            return state

        if action == self.DROPOFF:
            # Valid if passenger in taxi and taxi at destination
            if p == 4 and (r, c) == self.LOCS[d]:
                return (r, c, d, d)   # passenger delivered (loc = dest)
            return state

        return state

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal


    def optimal_plan(self, start: tuple, goal: tuple) -> list:
        """BFS shortest action sequence. Needed by ObservationGenerator."""
        if start == goal:
            return []
        from collections import deque
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in range(6):
                nxt = self.transition(state, action)
                if nxt in visited:
                    continue
                new_path = path + [action]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def action_name(self, action: int) -> str:
        return ["SOUTH", "NORTH", "EAST", "WEST", "PICKUP", "DROPOFF"][action]


# ── Factory functions ─────────────────────────────────────────────────────────

def make_frozen_lake(size: int = 4) -> FrozenLakeEnv:
    """Deterministic FrozenLake (4×4 or 8×8)."""
    return FrozenLakeEnv(size=size)


def make_frozen_lake_goals(env: FrozenLakeEnv) -> tuple:
    """
    Standard goal set: reach each goal cell on the map.
    Returns (start, true_goal, goal_set).
    If only one G cell, use nearby non-hole cells as decoy goals.
    """
    start     = env.start
    true_goal = env.goals[0]
    n         = env.size * env.size

    # Build decoy goals: non-hole, non-start cells
    all_safe = [s for s in range(n)
                if s not in env.holes and s != start and s != true_goal]
    # Pick 3 spread-out decoys
    step      = max(1, len(all_safe) // 3)
    goal_set  = [true_goal] + all_safe[::step][:3]
    return start, true_goal, goal_set


def make_taxi() -> TaxiEnv:
    """Standard Taxi environment."""
    return TaxiEnv()


def make_taxi_goals() -> tuple:
    """
    Standard Taxi goal set: deliver passenger to each of the 4 destinations.
    Returns (start, true_goal, goal_set).
    Start: taxi at (2,2), passenger at spot 0 (R=top-left).
    """
    env       = TaxiEnv()
    start     = (2, 2, 0, 3)   # taxi centre, passenger at R, dest=B
    goal_set  = [
        (0, 0, 0, 0),   # deliver to R (dest 0) — passenger at R (p=0)
        (0, 4, 1, 1),   # deliver to G (dest 1)
        (4, 0, 2, 2),   # deliver to Y (dest 2)
        (4, 3, 3, 3),   # deliver to B (dest 3) ← true goal
    ]
    true_goal = goal_set[3]
    return start, true_goal, goal_set# gr_benchmark/environments/gym_envs.py
"""
Gymnasium environment wrappers — Tier 1 (GREnvironment).

Wraps standard Gymnasium environments into the GR benchmark protocol.
These give industry users immediate access to well-known RL benchmarks
without any extra setup beyond `pip install gymnasium`.

Environments provided
---------------------
FrozenLakeEnv (4×4 and 8×8)
  A frozen lake grid where some cells are holes (terminal failure).
  Deterministic version used (is_slippery=False).
  4×4: 16 states, 4 actions, 3 goals (corners excluding start).
  Why useful: sparse rewards, dangerous states — tests whether
  recognisers can distinguish safe vs. risky goal-seeking paths.

TaxiEnv
  A 5×5 grid where a taxi must pick up a passenger and drop them off.
  State encodes: (taxi_row, taxi_col, passenger_loc, destination).
  6 actions: N, S, E, W, pickup, dropoff.
  500 states, fully deterministic.
  Why useful: multi-step structured goals, richer action vocabulary.
  Classic benchmark from Dietterich 2000.

Note on determinism
-------------------
Both environments are wrapped with is_slippery=False / deterministic=True.
Goal recognition requires deterministic transitions — stochastic envs
would make the training reward signal meaningless.
"""

from collections import deque
from gr_benchmark.core.environment import GREnvironment, ActionSpace


class FrozenLakeEnv(GREnvironment):
    TIER = 1
    """
    Deterministic FrozenLake wrapped as a GREnvironment (Tier 1).

    State:   integer (cell index, row-major: 0 = top-left)
    Goal:    integer (cell index)
    Actions: 0=LEFT, 1=DOWN, 2=RIGHT, 3=UP

    Holes are terminal states — transitions from a hole stay at the hole.
    The goal (bottom-right cell by default) is absorbing.

    Map key: S=start, F=frozen, H=hole, G=goal
    4×4 default:
      SFFF
      FHFH
      FFFH
      HFFG
    """

    LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3

    # Transition table: delta[action] = (dr, dc)
    _DELTAS = {LEFT: (0, -1), DOWN: (1, 0), RIGHT: (0, 1), UP: (-1, 0)}

    # Standard maps (matches Gymnasium defaults)
    MAPS = {
        4: ["SFFF", "FHFH", "FFFH", "HFFG"],
        8: ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF",
            "FFFFFHFF", "FFFHFFFF", "FHHFFFHF",
            "FHFFHFHF", "FFFHFFFG"],
    }

    def __init__(self, size: int = 4, desc: list = None):
        assert size in (4, 8) or desc is not None, \
            "Use size=4 or size=8, or provide a custom desc list"
        self.desc         = desc or self.MAPS[size]
        self.size         = len(self.desc)
        self.holes        = self._find_cells("H")
        self.goals        = self._find_cells("G")
        self.start        = self._find_cells("S")[0]
        self.action_space = ActionSpace(n=4)

    def _find_cells(self, char: str) -> list:
        result = []
        for r, row in enumerate(self.desc):
            for c, cell in enumerate(row):
                if cell == char:
                    result.append(r * self.size + c)
        return result

    def _rc(self, state: int):
        return divmod(state, self.size)

    def _state(self, r: int, c: int) -> int:
        return r * self.size + c

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        """All non-hole cells (holes are absorbing — no meaningful plan from them)."""
        n = self.size * self.size
        return [s for s in range(n) if s not in self.holes]

    def get_valid_actions(self, state: int) -> list:
        if state in self.holes:
            return []
        return [a for a in (self.LEFT, self.DOWN, self.RIGHT, self.UP)
                if self.transition(state, a) != state]

    def transition(self, state: int, action: int) -> int:
        if state in self.holes:
            return state   # absorbing
        r, c   = self._rc(state)
        dr, dc = self._DELTAS[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.size and 0 <= nc < self.size:
            return self._state(nr, nc)
        return state   # bounce at boundary

    def is_goal(self, state: int, goal: int) -> bool:
        return state == goal

    def action_name(self, action: int) -> str:
        return ["LEFT", "DOWN", "RIGHT", "UP"][action]

    def state_name(self, state: int) -> str:
        r, c = self._rc(state)
        return f"({r},{c})"


    def optimal_plan(self, start: int, goal: int) -> list:
        """BFS shortest action sequence. Needed by ObservationGenerator."""
        if start == goal:
            return []
        from collections import deque
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in range(4):
                nxt = self.transition(state, action)
                if nxt in visited or nxt in self.holes:
                    continue
                new_path = path + [action]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def is_hole(self, state: int) -> bool:
        return state in self.holes


class TaxiEnv(GREnvironment):
    TIER = 1
    """
    Deterministic Taxi-v3 wrapped as a GREnvironment (Tier 1).

    State: (taxi_row, taxi_col, passenger_loc, destination) as a tuple.
           passenger_loc: 0-3 = one of 4 pickup spots, 4 = in taxi.
           destination:   0-3 = one of 4 drop-off spots.

    Actions: 0=SOUTH, 1=NORTH, 2=EAST, 3=WEST, 4=PICKUP, 5=DROPOFF
    action_space.n = 6

    Pickup spots (standard): R=(0,0), G=(0,4), Y=(4,0), B=(4,3)
    5×5 grid with internal wall segments.

    Goal for recognition: (taxi_r, taxi_c, 4, dest) where passenger
    is in taxi and taxi is heading to destination dest.
    """

    SOUTH, NORTH, EAST, WEST, PICKUP, DROPOFF = 0, 1, 2, 3, 4, 5

    # Standard Taxi map walls (from Gymnasium Taxi-v3)
    # Internal walls block certain transitions
    _WALLS = {
        # (row, col, direction) → blocked if True
        (0, 1, EAST): True, (0, 2, WEST): True,
        (1, 1, EAST): True, (1, 2, WEST): True,
        (3, 0, EAST): True, (3, 1, WEST): True,
        (4, 0, EAST): True, (4, 1, WEST): True,
        (3, 2, EAST): True, (3, 3, WEST): True,
        (4, 2, EAST): True, (4, 3, WEST): True,
    }

    # Fixed pickup/dropoff locations
    LOCS = [(0, 0), (0, 4), (4, 0), (4, 3)]  # R, G, Y, B

    def __init__(self):
        self.grid_size    = 5
        self.action_space = ActionSpace(n=6)

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        """
        All valid (taxi_r, taxi_c, pass_loc, dest) tuples.
        pass_loc: 0-3 = at pickup spot, 4 = in taxi.
        dest: 0-3.
        """
        states = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                for p in range(5):      # 4 spots + in-taxi
                    for d in range(4):  # 4 destinations
                        states.append((r, c, p, d))
        return states

    def get_valid_actions(self, state: tuple) -> list:
        return [a for a in range(6)
                if self.transition(state, a) != state]

    def transition(self, state: tuple, action: int) -> tuple:
        r, c, p, d = state

        if action == self.SOUTH:
            nr = min(r + 1, self.grid_size - 1)
            if not self._WALLS.get((r, c, self.SOUTH), False) and \
               not self._WALLS.get((nr, c, self.NORTH), False):
                return (nr, c, p, d)
            return state

        if action == self.NORTH:
            nr = max(r - 1, 0)
            if not self._WALLS.get((r, c, self.NORTH), False) and \
               not self._WALLS.get((nr, c, self.SOUTH), False):
                return (nr, c, p, d)
            return state

        if action == self.EAST:
            nc = min(c + 1, self.grid_size - 1)
            if not self._WALLS.get((r, c, self.EAST), False):
                return (r, nc, p, d)
            return state

        if action == self.WEST:
            nc = max(c - 1, 0)
            if not self._WALLS.get((r, c, self.WEST), False):
                return (r, nc, p, d)
            return state

        if action == self.PICKUP:
            # Valid if passenger at a known spot and taxi is there
            if p < 4 and (r, c) == self.LOCS[p]:
                return (r, c, 4, d)   # passenger now in taxi
            return state

        if action == self.DROPOFF:
            # Valid if passenger in taxi and taxi at destination
            if p == 4 and (r, c) == self.LOCS[d]:
                return (r, c, d, d)   # passenger delivered (loc = dest)
            return state

        return state

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal


    def optimal_plan(self, start: tuple, goal: tuple) -> list:
        """BFS shortest action sequence. Needed by ObservationGenerator."""
        if start == goal:
            return []
        from collections import deque
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in range(6):
                nxt = self.transition(state, action)
                if nxt in visited:
                    continue
                new_path = path + [action]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def action_name(self, action: int) -> str:
        return ["SOUTH", "NORTH", "EAST", "WEST", "PICKUP", "DROPOFF"][action]


# ── Factory functions ─────────────────────────────────────────────────────────

def make_frozen_lake(size: int = 4) -> FrozenLakeEnv:
    """Deterministic FrozenLake (4×4 or 8×8)."""
    return FrozenLakeEnv(size=size)


def make_frozen_lake_goals(env: FrozenLakeEnv) -> tuple:
    """
    Standard goal set: reach each goal cell on the map.
    Returns (start, true_goal, goal_set).
    If only one G cell, use nearby non-hole cells as decoy goals.
    """
    start     = env.start
    true_goal = env.goals[0]
    n         = env.size * env.size

    # Build decoy goals: non-hole, non-start cells
    all_safe = [s for s in range(n)
                if s not in env.holes and s != start and s != true_goal]
    # Pick 3 spread-out decoys
    step      = max(1, len(all_safe) // 3)
    goal_set  = [true_goal] + all_safe[::step][:3]
    return start, true_goal, goal_set


def make_taxi() -> TaxiEnv:
    """Standard Taxi environment."""
    return TaxiEnv()


def make_taxi_goals() -> tuple:
    """
    Standard Taxi goal set: deliver passenger to each of the 4 destinations.
    Returns (start, true_goal, goal_set).
    Start: taxi at (2,2), passenger at spot 0 (R=top-left).
    """
    env       = TaxiEnv()
    start     = (2, 2, 0, 3)   # taxi centre, passenger at R, dest=B
    goal_set  = [
        (0, 0, 0, 0),   # deliver to R (dest 0) — passenger at R (p=0)
        (0, 4, 1, 1),   # deliver to G (dest 1)
        (4, 0, 2, 2),   # deliver to Y (dest 2)
        (4, 3, 3, 3),   # deliver to B (dest 3) ← true goal
    ]
    true_goal = goal_set[3]
    return start, true_goal, goal_set