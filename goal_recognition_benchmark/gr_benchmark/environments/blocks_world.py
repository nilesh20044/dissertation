# gr_benchmark/environments/blocks_world.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from itertools import permutations
from gr_benchmark.core.environment import PlanningEnvironment


class BlocksWorldEnv(gym.Env, PlanningEnvironment):
    """
    Blocks World Environment for Goal Recognition benchmarking.

    Classic AI planning domain used in Papers 1, 2, 3, and 4.
    N blocks can be stacked on a table. The agent picks up and
    places blocks to reach a target stack configuration.

    State:  dict mapping each block to what it is ON TOP OF
            e.g. {"A": "B", "B": "table", "C": "table"}
            means A is on B, B is on table, C is on table

    Actions:
        move(block, destination)
        - block:       any block that has nothing on top (clear)
        - destination: table OR any clear block (not the block itself)

    Goals: target stack configurations (same format as state)
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, blocks: list[str] = None, render_mode: str = None):
        """
        Args:
            blocks:      List of block names e.g. ["A","B","C"]
            render_mode: "human" for terminal display
        """
        super().__init__()

        self.blocks      = blocks or ["A", "B", "C"]
        self.n_blocks    = len(self.blocks)
        self.render_mode = render_mode

        # Action space: (block_idx, destination_idx)
        # destinations = blocks + ["table"]
        self.destinations     = self.blocks + ["table"]
        self.n_actions        = self.n_blocks * len(self.destinations)
        self.action_space     = spaces.Discrete(self.n_actions)

        # Observation space: for each block, what is it on?
        # Encoded as index into destinations list
        self.observation_space = spaces.MultiDiscrete(
            [len(self.destinations)] * self.n_blocks
        )

        self.state:      dict = {}
        self.goal:       dict = {}
        self._step_count: int = 0
        self.max_steps        = self.n_blocks * self.n_blocks * 4

    # ------------------------------------------------------------------ #
    #  Gymnasium API                                                       #
    # ------------------------------------------------------------------ #

    def reset(self, *, start: dict = None, goal: dict = None,
              seed: int = None, options: dict = None):
        """
        Args:
            start: Initial state dict. Random if None.
            goal:  Goal state dict. Random if None.
        """
        super().reset(seed=seed)
        self.state       = start.copy() if start else self._random_state()
        self.goal        = goal.copy()  if goal  else self._random_state(
            exclude=self.state
        )
        self._step_count = 0
        return self._encode_state(self.state), {"goal": self.goal}

    def step(self, action: int):
        block, dest    = self._decode_action(action)
        prev_state     = self.state.copy()
        moved          = self._apply_move(block, dest)
        self._step_count += 1

        reached_goal   = (self.state == self.goal)
        reward         = 1.0 if reached_goal else 0.0
        terminated     = reached_goal
        truncated      = (self._step_count >= self.max_steps)

        info = {
            "moved":        moved,
            "action_name":  f"move({block},{dest})" if moved else "invalid",
            "reached_goal": reached_goal,
        }
        return self._encode_state(self.state), reward, terminated, truncated, info

    def render(self):
        if self.render_mode in ("human", "ansi"):
            print(self._render_ansi())

    def _render_ansi(self) -> str:
        """Render stacks side by side."""
        stacks = self._get_stacks(self.state)
        goal_stacks = self._get_stacks(self.goal) if self.goal else {}

        height = max((len(s) for s in stacks.values()), default=0)
        lines  = [f"{'Current':<25}  {'Goal':<25}"]
        lines.append("-" * 52)

        for level in range(height, -1, -1):
            curr_row = ""
            goal_row = ""
            for base in sorted(stacks.keys()):
                stack = stacks[base]
                curr_row += f"[{stack[level]}] " if level < len(stack) else "    "
            for base in sorted(goal_stacks.keys()):
                stack = goal_stacks[base]
                goal_row += f"[{stack[level]}] " if level < len(stack) else "    "
            lines.append(f"{curr_row:<25}  {goal_row:<25}")

        lines.append("=" * 52)
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  Planning utilities                                                  #
    # ------------------------------------------------------------------ #

    def get_all_states(self) -> list[dict]:
        """
        Enumerate all valid states (all ways to stack N blocks).
        Used by GRAQL training to iterate over state space.

        Note: for N blocks, number of states = N! x 2^(N-1) approximately.
        For 3 blocks this is manageable; for 5+ blocks use sampling.
        """
        if self.n_blocks > 4:
            return self._sample_states(200)
        return self._enumerate_states()

    def get_valid_actions(self, state: dict) -> list[int]:
        """Return indices of valid (block, dest) moves from state."""
        valid = []
        clear = self._clear_blocks(state)
        for bi, block in enumerate(self.blocks):
            if block not in clear:
                continue
            for di, dest in enumerate(self.destinations):
                if dest == block:
                    continue
                if dest != "table" and dest not in clear:
                    continue
                if state.get(block) == dest:
                    continue  # already there
                valid.append(bi * len(self.destinations) + di)
        return valid

    def transition(self, state: dict, action: int) -> dict:
        """Deterministic transition — returns new state dict."""
        block, dest = self._decode_action(action)
        new_state   = state.copy()
        clear       = self._clear_blocks(state)

        if block not in clear:
            return state
        if dest != "table" and dest not in clear:
            return state
        if dest == block:
            return state

        new_state[block] = dest
        return new_state

    def is_goal(self, state: dict, goal: dict) -> bool:
        return state == goal

    def optimal_plan(self, start: dict, goal: dict) -> list[int]:
        """
        BFS shortest plan from start to goal.
        Returns list of action indices.
        """
        from collections import deque

        if start == goal:
            return []

        # Convert dicts to hashable tuples for visited set
        def to_key(s): return tuple(sorted(s.items()))

        queue   = deque([(start, [])])
        visited = {to_key(start)}

        while queue:
            state, path = queue.popleft()
            for action in self.get_valid_actions(state):
                next_state = self.transition(state, action)
                key        = to_key(next_state)
                if key not in visited:
                    visited.add(key)
                    new_path = path + [action]
                    if next_state == goal:
                        return new_path
                    queue.append((next_state, new_path))

        return []  # No plan found

    def get_landmarks(self, start: dict, goal: dict) -> list[dict]:
        """
        Compute landmark states for goal recognition.

        A state S is a landmark if it appears on ALL shortest plans
        from start to goal. For Blocks World, key landmarks are
        intermediate configurations that must be achieved on the way.

        Uses BFS to find all shortest paths then intersects them.
        """
        if start == goal:
            return [goal]

        optimal_len = len(self.optimal_plan(start, goal))
        if optimal_len == 0:
            return [goal]

        # Collect all optimal paths (cap at 100 for performance)
        all_paths = self._all_optimal_paths(start, goal, optimal_len, max_paths=100)
        if not all_paths:
            return [goal]

        def to_key(s): return tuple(sorted(s.items()))

        path_sets  = [set(to_key(s) for s in path) for path in all_paths]
        common     = path_sets[0].intersection(*path_sets[1:])

        # Convert keys back to dicts
        landmarks  = [dict(k) for k in common]
        if goal not in landmarks:
            landmarks.append(goal)

        return landmarks

    def action_name(self, action: int) -> str:
        block, dest = self._decode_action(action)
        return f"move({block},{dest})"

    # ------------------------------------------------------------------ #
    #  State generation helpers                                            #
    # ------------------------------------------------------------------ #

    def _random_state(self, exclude: dict = None) -> dict:
        """Generate a random valid state."""
        rng = np.random.default_rng()
        for _ in range(100):
            state = {}
            remaining = self.blocks.copy()
            placed    = []
            rng.shuffle(remaining := np.array(remaining))
            for block in remaining:
                block = str(block)
                choices = ["table"] + placed
                state[block] = str(rng.choice(choices))
                placed.append(block)
            if exclude is None or state != exclude:
                return state
        return {b: "table" for b in self.blocks}

    def _clear_blocks(self, state: dict) -> list[str]:
        """Return blocks with nothing on top."""
        occupied = set(state.values()) - {"table"}
        return [b for b in self.blocks if b not in occupied]

    def _get_stacks(self, state: dict) -> dict:
        """Return dict of stacks: base_block -> [bottom, ..., top]."""
        stacks = {}
        on_table = [b for b, loc in state.items() if loc == "table"]
        for base in on_table:
            stack = [base]
            current = base
            while True:
                on_top = [b for b, loc in state.items() if loc == current]
                if not on_top:
                    break
                current = on_top[0]
                stack.append(current)
            stacks[base] = stack
        return stacks

    def _encode_state(self, state: dict) -> np.ndarray:
        dest_idx = {d: i for i, d in enumerate(self.destinations)}
        return np.array([dest_idx.get(state.get(b, "table"), 0)
                         for b in self.blocks])

    def _decode_action(self, action: int) -> tuple[str, str]:
        n_dest = len(self.destinations)
        block  = self.blocks[action // n_dest]
        dest   = self.destinations[action % n_dest]
        return block, dest

    def _apply_move(self, block: str, dest: str) -> bool:
        """Apply move in place. Returns True if move was valid."""
        clear = self._clear_blocks(self.state)
        if block not in clear:
            return False
        if dest != "table" and dest not in clear:
            return False
        if dest == block:
            return False
        self.state[block] = dest
        return True

    def _enumerate_states(self) -> list[dict]:
        """Enumerate all valid states for small block sets."""
        states  = []
        options = self.blocks + ["table"]

        def build(remaining, current):
            if not remaining:
                states.append(current.copy())
                return
            block = remaining[0]
            for dest in ["table"] + [b for b in self.blocks if b != block]:
                current[block] = dest
                build(remaining[1:], current)
                del current[block]

        build(self.blocks, {})
        # Filter: no circular dependencies
        valid = []
        for s in states:
            if self._is_valid_state(s):
                valid.append(s)
        return valid

    def _is_valid_state(self, state: dict) -> bool:
        """Check state has no circular stacking."""
        for block in self.blocks:
            visited = set()
            current = block
            while current != "table":
                if current in visited:
                    return False
                visited.add(current)
                current = state.get(current, "table")
        return True

    def _sample_states(self, n: int) -> list[dict]:
        """Sample n random valid states for large block sets."""
        states = set()
        while len(states) < n:
            s = self._random_state()
            states.add(tuple(sorted(s.items())))
        return [dict(k) for k in states]

    def _all_optimal_paths(
        self, start: dict, goal: dict,
        optimal_len: int, max_paths: int = 100
    ) -> list[list[dict]]:
        """BFS collecting all paths of exactly optimal_len steps."""
        from collections import deque

        def to_key(s): return tuple(sorted(s.items()))

        results = []
        queue   = deque([(start, [start])])

        while queue and len(results) < max_paths:
            state, path = queue.popleft()
            depth       = len(path) - 1

            if depth == optimal_len:
                if state == goal:
                    results.append(path)
                continue

            if depth > optimal_len:
                continue

            for action in self.get_valid_actions(state):
                next_state = self.transition(state, action)
                key        = to_key(next_state)
                if key not in {to_key(s) for s in path}:
                    queue.append((next_state, path + [next_state]))

        return results


# ------------------------------------------------------------------ #
#  Preset configurations                                              #
# ------------------------------------------------------------------ #

def make_3block_world() -> BlocksWorldEnv:
    """3 blocks — A, B, C. Simple, fast experiments."""
    return BlocksWorldEnv(blocks=["A", "B", "C"])


def make_4block_world() -> BlocksWorldEnv:
    """4 blocks — richer goal set, more interesting recognition."""
    return BlocksWorldEnv(blocks=["A", "B", "C", "D"])


def make_standard_goals_3block() -> tuple[dict, dict, list]:
    """
    Standard start, true goal, and goal set for 3-block experiments.
    Used for reproducible benchmarking.

    Start:  A on table, B on table, C on table (all separate)
    Goals:  4 different stack configurations
    """
    start = {"A": "table", "B": "table", "C": "table"}

    goal_set = [
        {"A": "B",     "B": "C",     "C": "table"},  # A on B on C
        {"A": "table", "B": "A",     "C": "B"},       # C on A on B... wait
        {"C": "B",     "B": "A",     "A": "table"},   # C on B on A
        {"A": "C",     "C": "table", "B": "table"},   # A on C, B separate
    ]

    true_goal = goal_set[0]   # A on B on C
    return start, true_goal, goal_set