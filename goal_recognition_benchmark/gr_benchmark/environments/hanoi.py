# gr_benchmark/environments/hanoi.py
"""
Tower of Hanoi Environment — Tier 2 (PlanningEnvironment).

Classic AI planning benchmark. Used directly in Amado et al. 2022 (AAAI-22)
and referenced in Pereira et al. 2020 for structured domain evaluation.

Why useful for goal recognition:
- Highly structured: the optimal plan to each goal is unique and
  sharply different from plans to other goals.
- Landmark recognisers excel here — disk positions are strong landmarks.
- GRAQL MaxUtil and DivPoint also perform well (Q-values are discriminative).
- Strongly contrasts with open grid where many equally-optimal paths exist.

State representation:
  Tuple of length n_disks where state[i] = peg that disk i sits on.
  Disk 0 = smallest, disk n_disks-1 = largest.
  Example (3 disks, 3 pegs): (0, 0, 0) = all disks on peg 0.

Actions:
  action = disk_index * n_pegs + target_peg
  action_space.n = n_disks * n_pegs
  (Not all actions are valid — only those satisfying Hanoi constraints.)

Hanoi constraints (must hold for a move to be valid):
  1. Disk i is on top of its current peg (no smaller disk above it).
  2. Target peg has no smaller disk on top (or is empty).
  3. Disk is not already on the target peg.
"""

from collections import deque
from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace


class HanoiEnv(PlanningEnvironment):
    TIER = 2
    """
    Tower of Hanoi with configurable disks and pegs.

    State:   tuple of ints — state[i] = peg index for disk i
    Goal:    tuple of ints — desired peg index for each disk
    Actions: integers 0..(n_disks*n_pegs - 1)
             action = disk * n_pegs + target_peg
    """

    def __init__(self, n_disks: int = 3, n_pegs: int = 3):
        assert 2 <= n_disks <= 6, "n_disks must be 2-6 (6 → 720 states)"
        assert n_pegs >= 2,        "Need at least 2 pegs"
        self.n_disks      = n_disks
        self.n_pegs       = n_pegs
        self.action_space = ActionSpace(n=n_disks * n_pegs)

    # ── GREnvironment ─────────────────────────────────────────────────

    def get_all_states(self) -> list:
        """
        All valid Hanoi states.
        A state is valid if no disk sits on top of a smaller disk on the
        same peg — that is, for any two disks i < j (i is smaller),
        if state[i] == state[j] then i must be physically above j.

        Since larger index = larger disk, and a peg is a stack where
        smaller disks must sit on top, any assignment of disks to pegs
        is technically valid as a state (the stacking constraint is
        maintained automatically by the valid-action filter).
        We enumerate all n_pegs^n_disks assignments.
        """
        from itertools import product
        return [
            tuple(assignment)
            for assignment in product(range(self.n_pegs), repeat=self.n_disks)
        ]

    def get_valid_actions(self, state: tuple) -> list:
        """Return valid moves: only if Hanoi constraints are satisfied."""
        valid = []
        tops  = self._top_disks(state)  # top disk on each peg (smallest = top)
        for disk in range(self.n_disks):
            src_peg = state[disk]
            # Disk must be on top of its peg
            if tops[src_peg] != disk:
                continue
            for tgt_peg in range(self.n_pegs):
                if tgt_peg == src_peg:
                    continue
                # Target peg must be empty or have a larger disk on top
                if tops[tgt_peg] is None or tops[tgt_peg] > disk:
                    valid.append(disk * self.n_pegs + tgt_peg)
        return valid

    def transition(self, state: tuple, action: int) -> tuple:
        """Move disk to target peg (pure function — no side effects)."""
        disk    = action // self.n_pegs
        tgt_peg = action  % self.n_pegs
        tops    = self._top_disks(state)
        src_peg = state[disk]

        # Validity check (transition is still well-defined for invalid actions
        # — returns state unchanged, same as wall bounce in grid envs)
        if tops[src_peg] != disk:
            return state
        if tgt_peg == src_peg:
            return state
        if tops[tgt_peg] is not None and tops[tgt_peg] < disk:
            return state  # smaller disk on target — can't place larger on it

        new_state       = list(state)
        new_state[disk] = tgt_peg
        return tuple(new_state)

    def is_goal(self, state: tuple, goal: tuple) -> bool:
        return state == goal

    def action_name(self, action: int) -> str:
        disk    = action // self.n_pegs
        tgt_peg = action  % self.n_pegs
        return f"disk{disk}→peg{tgt_peg}"

    def state_name(self, state: tuple) -> str:
        return "".join(str(p) for p in state)

    # ── PlanningEnvironment ───────────────────────────────────────────

    def optimal_plan(self, start: tuple, goal: tuple) -> list:
        """BFS shortest plan from start to goal."""
        if start == goal:
            return []
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in self.get_valid_actions(state):
                nxt = self.transition(state, action)
                if nxt in visited:
                    continue
                new_path = path + [action]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def get_landmarks(self, start: tuple, goal: tuple) -> list:
        """
        BFS-intersection landmarks.
        For Hanoi, many intermediate disk configurations are true landmarks —
        they appear on ALL optimal paths (unlike open grid where paths diverge).
        This makes Hanoi an excellent domain for Landmark recognisers.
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

    def _top_disks(self, state: tuple) -> list:
        """
        For each peg, return the index of the TOP (smallest) disk on it,
        or None if the peg is empty.
        """
        tops = [None] * self.n_pegs
        # Iterate smallest disk first — last assignment wins (smallest = top)
        for disk in range(self.n_disks):
            peg = state[disk]
            if tops[peg] is None or disk < tops[peg]:
                tops[peg] = disk
        return tops

    def _all_paths_within(self, start, goal, max_len, max_paths=500):
        results = []

        def dfs(state, path, visited):
            if len(results) >= max_paths:
                return
            if state == goal:
                results.append(list(path))
                return
            if len(path) >= max_len:
                return
            for action in self.get_valid_actions(state):
                nxt = self.transition(state, action)
                if nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    dfs(nxt, path, visited)
                    path.pop()
                    visited.remove(nxt)

        dfs(start, [start], {start})
        return results

    def pegs_summary(self, state: tuple) -> dict:
        """Return {peg: [disks from bottom to top]} — useful for display."""
        pegs = {p: [] for p in range(self.n_pegs)}
        # Add disks largest-first so index 0 = bottom
        for disk in range(self.n_disks - 1, -1, -1):
            pegs[state[disk]].append(disk)
        return pegs


# ── Factory functions ─────────────────────────────────────────────────────────

def make_hanoi(n_disks: int = 3, n_pegs: int = 3) -> HanoiEnv:
    """Standard Tower of Hanoi environment."""
    return HanoiEnv(n_disks=n_disks, n_pegs=n_pegs)


def make_hanoi_goals(env: HanoiEnv) -> tuple:
    """
    Standard goal set: all disks on each peg (n_pegs goals total).
    Returns (start, true_goal, goal_set).

    Start: all disks on peg 0.
    Goals: all disks on peg 0, 1, 2, ... (n_pegs goals).
    True goal: all disks on peg n_pegs-1 (the classic Hanoi problem).

    Note: goal_set includes start (peg 0) by design — this keeps
    |goal_set| == n_pegs as the test expects. In experiments, always
    use a non-start peg as true_goal so recognition is non-trivial.
    """
    start     = tuple([0] * env.n_disks)         # all on peg 0
    goal_set  = [tuple([p] * env.n_disks)
                 for p in range(env.n_pegs)]      # peg 0, 1, 2, ...
    true_goal = goal_set[-1]                      # all on last peg
    return start, true_goal, goal_set