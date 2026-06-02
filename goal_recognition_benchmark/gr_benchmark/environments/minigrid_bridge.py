# gr_benchmark/environments/minigrid_bridge.py
"""
MiniGrid environment bridge — Tier 2 (PlanningEnvironment).

MiniGrid is the PRIMARY test domain from Amado et al. 2022 (AAAI-22).
Installing this gives you direct comparison with paper-reported numbers.

Installation:
    pip install minigrid

MiniGrid environments used in the paper:
    MiniGrid-Empty-9x9-v0      (open grid — paper baseline)
    MiniGrid-LavaCrossingS9N1  (lava obstacles — structured paths)
    MiniGrid-FourRooms-20x20   (four-room topology)

State representation (our encoding):
    (agent_row, agent_col, agent_dir) — tuple of 3 integers
    agent_dir: 0=right, 1=down, 2=left, 3=up (MiniGrid convention)

    NOTE: We flatten the MiniGrid partial-obs image into a position tuple.
    This matches the paper's approach of using the agent's true position
    (the Q-learner trains with full knowledge of its position even though
    the GRAQL recogniser only sees partial observations).

Usage:
    from gr_benchmark.environments.minigrid_bridge import (
        MiniGridBridge, make_minigrid_empty, MINIGRID_AVAILABLE
    )
    if MINIGRID_AVAILABLE:
        env = make_minigrid_empty(size=9)
"""

MINIGRID_AVAILABLE = False

try:
    import gymnasium
    import minigrid                                       # pip install minigrid
    from minigrid.core.grid import Grid
    from minigrid.wrappers import FullyObsWrapper
    from collections import deque
    from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace

    MINIGRID_AVAILABLE = True

    class MiniGridBridge(PlanningEnvironment):
        """
        MiniGrid wrapped as a PlanningEnvironment (Tier 2).

        State:   (row, col, dir) — agent position + facing direction
        Goal:    (row, col) — target cell (direction ignored at goal)
        Actions: 0=turn-left, 1=turn-right, 2=move-forward
                 (MiniGrid default action set)

        NOTE: We restrict to the 3 movement actions (turn-left, turn-right,
        move-forward) and drop pickup/drop/toggle/done which are not
        relevant for navigation goal recognition.
        """

        TURN_LEFT = 0
        TURN_RIGHT = 1
        MOVE_FORWARD = 2

        def __init__(self, env_id: str, max_episode_steps: int = 200):
            raw             = gymnasium.make(env_id, render_mode=None)
            self._env       = FullyObsWrapper(raw)
            self._env_id    = env_id
            self._size      = raw.unwrapped.width
            self.action_space = ActionSpace(n=3)  # turn-L, turn-R, forward

            # Pre-compute full state space + transitions via reset+step
            self._walls     = self._find_walls()

        # ── Wall detection ─────────────────────────────────────────────

        def _find_walls(self) -> set:
            """Identify wall cells by resetting and reading the grid."""
            obs, _ = self._env.reset(seed=0)
            walls  = set()
            size   = self._size
            # obs["image"] shape: (width, height, 3) — channel 0 = object type
            # object type 2 = wall (OBJECT_TO_IDX["wall"] = 2)
            img = obs["image"]
            for r in range(size):
                for c in range(size):
                    if img[c, r, 0] == 2:   # note: MiniGrid x=col, y=row
                        walls.add((r, c))
            return walls

        # ── GREnvironment ─────────────────────────────────────────────

        def get_all_states(self) -> list:
            states = []
            for r in range(self._size):
                for c in range(self._size):
                    if (r, c) not in self._walls:
                        for d in range(4):
                            states.append((r, c, d))
            return states

        def get_valid_actions(self, state: tuple) -> list:
            return [a for a in (self.TURN_LEFT, self.TURN_RIGHT, self.MOVE_FORWARD)
                    if self.transition(state, a) != state]

        def transition(self, state: tuple, action: int) -> tuple:
            r, c, d = state
            if action == self.TURN_LEFT:
                return (r, c, (d - 1) % 4)
            if action == self.TURN_RIGHT:
                return (r, c, (d + 1) % 4)
            if action == self.MOVE_FORWARD:
                # dir: 0=right, 1=down, 2=left, 3=up
                _DELTAS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}
                dr, dc  = _DELTAS[d]
                nr, nc  = r + dr, c + dc
                if 0 <= nr < self._size and 0 <= nc < self._size \
                        and (nr, nc) not in self._walls:
                    return (nr, nc, d)
            return state

        def is_goal(self, state: tuple, goal: tuple) -> bool:
            # Goal is a (row, col) or (row, col, dir) — match on position only
            return state[0] == goal[0] and state[1] == goal[1]

        def action_name(self, action: int) -> str:
            return ["TURN_L", "TURN_R", "FORWARD"][action]

        # ── PlanningEnvironment ───────────────────────────────────────

        def optimal_plan(self, start: tuple, goal: tuple) -> list:
            """BFS over (row, col, dir) state space."""
            if self.is_goal(start, goal):
                return []
            queue   = deque([(start, [])])
            visited = {start}
            while queue:
                state, path = queue.popleft()
                for action in (self.TURN_LEFT, self.TURN_RIGHT, self.MOVE_FORWARD):
                    nxt = self.transition(state, action)
                    if nxt in visited:
                        continue
                    new_path = path + [action]
                    if self.is_goal(nxt, goal):
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))
            return []

        def get_landmarks(self, start: tuple, goal: tuple) -> list:
            opt_len = len(self.optimal_plan(start, goal))
            if opt_len == 0:
                return [start, goal]
            paths = self._all_paths_within(start, goal, opt_len + 1)
            if not paths:
                return [start, goal]
            sets      = [set(p) for p in paths]
            landmarks = sets[0].intersection(*sets[1:])
            landmarks.update({start, goal})
            return list(landmarks)

        def _all_paths_within(self, start, goal, max_len, max_paths=200):
            results = []
            def dfs(state, path, visited):
                if len(results) >= max_paths: return
                if self.is_goal(state, goal):
                    results.append(list(path)); return
                if len(path) >= max_len: return
                for a in (self.TURN_LEFT, self.TURN_RIGHT, self.MOVE_FORWARD):
                    nxt = self.transition(state, a)
                    if nxt not in visited:
                        visited.add(nxt); path.append(nxt)
                        dfs(nxt, path, visited)
                        path.pop(); visited.remove(nxt)
            dfs(start, [start], {start})
            return results

    # ── Factory functions ─────────────────────────────────────────────

    def make_minigrid_empty(size: int = 9) -> "MiniGridBridge":
        """MiniGrid empty grid — paper's baseline domain."""
        return MiniGridBridge(f"MiniGrid-Empty-{size}x{size}-v0")

    def make_minigrid_lava() -> "MiniGridBridge":
        """MiniGrid lava crossing — structured obstacle navigation."""
        return MiniGridBridge("MiniGrid-LavaCrossingS9N1-v0")

    def make_minigrid_goals(env: "MiniGridBridge", n_goals: int = 4) -> tuple:
        """
        Standard goal set: n_goals spread across the empty cells.
        Returns (start, true_goal, goal_set).
        """
        import random
        states    = env.get_all_states()
        positions = list({(s[0], s[1]) for s in states})
        random.seed(42)
        random.shuffle(positions)
        goal_set  = positions[:n_goals]
        start     = (1, 1, 0)          # top-left corner, facing right
        true_goal = goal_set[-1]
        return start, true_goal, goal_set

except ImportError:
    # MiniGrid not installed — stubs so imports don't crash
    def make_minigrid_empty(size: int = 9):
        raise ImportError(
            "MiniGrid not installed. Run:  pip install minigrid\n"
            "MiniGrid is the primary test domain from Amado et al. AAAI-22."
        )

    def make_minigrid_lava():
        raise ImportError("MiniGrid not installed. Run:  pip install minigrid")

    def make_minigrid_goals(env, n_goals: int = 4):
        raise ImportError("MiniGrid not installed. Run:  pip install minigrid")

    class MiniGridBridge:
        def __init__(self, *args, **kwargs):
            raise ImportError("MiniGrid not installed. Run:  pip install minigrid")