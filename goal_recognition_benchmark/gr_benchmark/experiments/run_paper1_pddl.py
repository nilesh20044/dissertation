# gr_benchmark/environments/pddl_environment.py
"""
Pure-Python PDDL Environment
=============================
Wraps pyperplan to give LandmarkRecogniser access to the official
Pereira 2020 benchmark dataset (15 STRIPS domains).

Install:
    pip install pyperplan

How it works
------------
pyperplan parses PDDL and grounds every action to concrete operators.
States are frozensets of ground PDDL fact strings.
We do our own BFS — no goal-directed pruning — so all goals share
the same environment object (one grounding, multiple goals).

File format (Pereira 2020 dataset)
-----------------------------------
Each .tar.bz2 contains:
  domain.pddl    — PDDL domain (STRIPS)
  template.pddl  — initial state + dummy goal
  hyps.dat       — candidate goals, one per line  e.g. "(on a b),(ontable b)"
  obs.dat        — observed actions, one per line  e.g. "(pick-up a)"
  real_hyp.dat   — true goal (same format as one line of hyps.dat)
"""

from __future__ import annotations

import os
import re
import tarfile
import tempfile
from collections import deque
from pathlib import Path

from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace


# ─────────────────────────────────────────────────────────────────
#  Environment
# ─────────────────────────────────────────────────────────────────

class PDDLEnvironment(PlanningEnvironment):
    """
    PlanningEnvironment over a grounded PDDL task.

    State  = frozenset of ground-fact strings, e.g.
             frozenset({"(on a b)", "(ontable c)", "(clear a)"})
    Action = pyperplan Operator object  (hashable, has .name)
    Goal   = frozenset of ground-fact strings (goal facts must be ⊆ state)
    """

    TIER = 2

    def __init__(self, task, domain_name: str = "PDDL"):
        self._task        = task
        self.domain_name  = domain_name
        self.action_space = ActionSpace(n=len(task.operators))

        # Index operators by normalised name for obs.dat lookup
        self._op_by_name: dict[str, object] = {}
        for op in task.operators:
            self._op_by_name[op.name.lower()] = op
            # Also index stripped of spaces: "(pick-up a)" → "pick-upa"
            self._op_by_name[_strip(op.name)] = op

        # Lazy-cached reachable state list
        self._states_cache: list | None = None

    # ── GREnvironment ────────────────────────────────────────────

    def get_all_states(self) -> list:
        if self._states_cache is None:
            self._states_cache = list(self._bfs_all(self._task.initial_state))
        return self._states_cache

    def get_valid_actions(self, state) -> list:
        s = _fs(state)
        return [op for op in self._task.operators if op.preconditions <= s]

    def transition(self, state, action) -> frozenset:
        s = _fs(state)
        return frozenset((s | action.add_effects) - action.del_effects)

    def is_goal(self, state, goal) -> bool:
        return _fs(goal) <= _fs(state)

    def reset(self):
        return self._task.initial_state

    # ── PlanningEnvironment ───────────────────────────────────────

    def optimal_plan(self, start, goal) -> list:
        """BFS shortest action sequence from start to goal."""
        s, g = _fs(start), _fs(goal)
        if g <= s:
            return []
        queue   = deque([(s, [])])
        visited = {s}
        while queue:
            state, path = queue.popleft()
            for op in self._task.operators:
                if op.preconditions <= state:
                    nxt = frozenset((state | op.add_effects) - op.del_effects)
                    if nxt in visited:
                        continue
                    new_path = path + [op]
                    if g <= nxt:
                        return new_path
                    if len(new_path) < 30:      # depth cap for large domains
                        visited.add(nxt)
                        queue.append((nxt, new_path))
        return []

    def get_landmarks(self, start, goal) -> list:
        """
        States on ALL shortest plans from start to goal.
        Intersection of DFS-enumerated optimal-length paths.
        """
        opt_len = len(self.optimal_plan(start, goal))
        if opt_len == 0:
            s, g = _fs(start), _fs(goal)
            return [s, g]

        paths = self._all_optimal_paths(_fs(start), _fs(goal), opt_len)
        if not paths:
            return [_fs(start), _fs(goal)]

        landmark_set = paths[0].copy()
        for p in paths[1:]:
            landmark_set &= p
        landmark_set.add(_fs(start))
        landmark_set.add(_fs(goal))
        return list(landmark_set)

    # ── Public helper for obs.dat ─────────────────────────────────

    def op_from_obs(self, obs_line: str):
        """
        Convert one line from obs.dat to an Operator.
        obs.dat uses format: "(move-car c1 l1 l2)" or "move-car c1 l1 l2"
        Returns None if not found.
        """
        key = _strip(obs_line)
        if key in self._op_by_name:
            return self._op_by_name[key]
        # Try trimming parens
        bare = obs_line.strip().lstrip("(").rstrip(")")
        key2 = _strip(bare)
        return self._op_by_name.get(key2)

    @property
    def initial_state(self) -> frozenset:
        return self._task.initial_state

    # ── Internal ─────────────────────────────────────────────────

    def _bfs_all(self, init, cap: int = 100_000) -> set:
        visited = {init}
        queue   = deque([init])
        while queue and len(visited) < cap:
            state = queue.popleft()
            for op in self._task.operators:
                if op.preconditions <= state:
                    nxt = frozenset((state | op.add_effects) - op.del_effects)
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        return visited

    def _all_optimal_paths(self, start: frozenset, goal: frozenset,
                            opt_len: int, max_paths: int = 300) -> list[set]:
        """
        Returns list of state-sets, one per collected optimal path.
        (We collect sets not lists to make intersection fast.)
        """
        results = []

        def dfs(state, depth, visited_states):
            if len(results) >= max_paths:
                return
            if goal <= state:
                results.append(set(visited_states))
                return
            if depth >= opt_len:
                return
            for op in self._task.operators:
                if op.preconditions <= state:
                    nxt = frozenset((state | op.add_effects) - op.del_effects)
                    if nxt not in visited_states:
                        visited_states.add(nxt)
                        dfs(nxt, depth + 1, visited_states)
                        visited_states.remove(nxt)

        dfs(start, 0, {start})
        return results


# ─────────────────────────────────────────────────────────────────
#  Dataset loader
# ─────────────────────────────────────────────────────────────────

def load_pddl_problem(tar_path: str) -> tuple:
    """
    Load one .tar.bz2 problem from the official Pereira 2020 dataset.

    Returns
    -------
    (env, init_state, true_goal, goal_set, obs_actions, obs_pct)

    env         : PDDLEnvironment
    init_state  : frozenset
    true_goal   : frozenset  (goal facts)
    goal_set    : list[frozenset]
    obs_actions : list[str]  (raw action strings from obs.dat)
    obs_pct     : float      (observability, inferred from filename)
    """
    _require_pyperplan()
    from pyperplan.pddl.parser import Parser
    from pyperplan import grounding

    with tempfile.TemporaryDirectory() as tmpdir:
        with tarfile.open(tar_path, "r:bz2") as tar:
            tar.extractall(tmpdir)

        domain_f   = _find_file(tmpdir, "domain.pddl")
        problem_f  = _find_file(tmpdir, "template.pddl")
        hyps_f     = _find_file(tmpdir, "hyps.dat")
        obs_f      = _find_file(tmpdir, "obs.dat")
        real_f     = _find_file(tmpdir, "real_hyp.dat")

        for name, path in [("domain.pddl", domain_f),
                            ("template.pddl", problem_f),
                            ("hyps.dat", hyps_f),
                            ("obs.dat", obs_f),
                            ("real_hyp.dat", real_f)]:
            if not path:
                raise FileNotFoundError(f"{name} not found in {tar_path}")

        # Parse PDDL
        parser  = Parser(domain_f, problem_f)
        domain  = parser.parse_domain()
        problem = parser.parse_problem(domain)
        task    = grounding.ground(problem)

        env   = PDDLEnvironment(task, domain_name=Path(tar_path).parent.name)
        facts = task.facts          # all grounded fact strings

        # Parse goals
        goal_set  = _parse_goals(hyps_f,  facts)
        true_goal = _parse_goals(real_f,  facts)
        true_goal = true_goal[0] if true_goal else (goal_set[0] if goal_set else frozenset())

        # Parse observations
        obs_actions = _parse_obs(obs_f)

        # Infer observability from filename  e.g. pb1_hyp-1_10_1.tar.bz2 → 0.10
        obs_pct = _infer_obs_pct(tar_path)

        return env, task.initial_state, true_goal, goal_set, obs_actions, obs_pct


def load_domain_dir(domain_dir: str, max_problems: int = None) -> list[dict]:
    """
    Load all .tar.bz2 files from a domain directory.

    Returns list of dicts with keys:
      path, name, env, init, true_goal, goals, obs_actions, obs_pct
    """
    problems  = []
    # Files may be in subdirectories (e.g. blocks-world/10/*.tar.bz2)
    tar_files = sorted(Path(domain_dir).rglob("*.tar.bz2"))
    if not tar_files:
        print(f"    [debug] No .tar.bz2 found under: {domain_dir}")
        print(f"    [debug] Contents: {list(Path(domain_dir).iterdir())[:5]}")
    else:
        print(f"    Found {len(tar_files)} problems", end=" ")
    if max_problems:
        tar_files = tar_files[:max_problems]

    for f in tar_files:
        try:
            env, init, true_goal, goals, obs_actions, obs_pct = \
                load_pddl_problem(str(f))
            problems.append({
                "path":        str(f),
                "name":        f.stem,
                "env":         env,
                "init":        init,
                "true_goal":   true_goal,
                "goals":       goals,
                "obs_actions": obs_actions,
                "obs_pct":     obs_pct,
            })
        except Exception as e:
            print(f"  [skip] {f.name}: {e}")

    return problems


def simulate_observations(env: PDDLEnvironment,
                           init: frozenset,
                           obs_actions: list[str]) -> list[tuple]:
    """
    Simulate action observations from init state.

    Returns list of (state, operator, next_state) tuples —
    compatible with our Observation objects.
    Skips actions not found in the grounded domain.
    """
    result = []
    state  = init

    for line in obs_actions:
        op = env.op_from_obs(line)
        if op is None:
            continue
        if op.preconditions <= state:
            nxt = frozenset((state | op.add_effects) - op.del_effects)
            result.append((state, op, nxt))
            state = nxt
        # If preconditions not met (noisy obs), skip silently

    return result


# ─────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────

def _fs(x) -> frozenset:
    """Normalise anything to frozenset."""
    if isinstance(x, frozenset):
        return x
    if isinstance(x, (set, list, tuple)):
        return frozenset(x)
    return x


def _strip(s: str) -> str:
    """Remove spaces and parentheses, lowercase — for op name lookup."""
    return s.strip().lower().replace(" ", "").replace("(", "").replace(")", "")


def _find_file(root: str, name: str) -> str | None:
    for dirpath, _, files in os.walk(root):
        if name in files:
            return os.path.join(dirpath, name)
    return None


def _parse_goals(dat_file: str, task_facts: frozenset) -> list[frozenset]:
    """
    Parse hyps.dat or real_hyp.dat into list of frozensets of fact strings.

    Each line: comma-separated PDDL literals, e.g.
        (on a b),(ontable c),(clear a)
    We match against the grounded task facts.
    """
    goals = []
    # Build a lookup: normalised fact string → original task fact string
    fact_lookup = {_norm(str(f)): str(f) for f in task_facts}

    with open(dat_file) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw_facts = re.findall(r'\([^()]+\)', line)
            matched   = frozenset(
                fact_lookup[_norm(rf)]
                for rf in raw_facts
                if _norm(rf) in fact_lookup
            )
            if matched:
                goals.append(matched)

    return goals


def _parse_obs(obs_file: str) -> list[str]:
    with open(obs_file) as fh:
        return [l.strip() for l in fh if l.strip()]


def _norm(s: str) -> str:
    """Normalise fact string for matching: lower, strip spaces."""
    return s.strip().lower().replace(" ", "")


def _infer_obs_pct(tar_path: str) -> float:
    """
    Infer observability from path.
    Dataset structure: blocks-world/10/*.tar.bz2 → 0.10
                       blocks-world/100/*.tar.bz2 → 1.00
    Falls back to filename regex: pb1_hyp-1_10_1.tar.bz2 → 0.10
    """
    p = Path(tar_path)
    # Try parent directory name first (most reliable)
    try:
        pct = int(p.parent.name)
        return pct / 100.0
    except ValueError:
        pass
    # Fallback: filename regex
    m = re.search(r'_(\d+)_\d+$', p.stem)
    if m:
        return int(m.group(1)) / 100.0
    return 1.0


def _require_pyperplan():
    try:
        import pyperplan  # noqa
    except ImportError:
        raise ImportError(
            "\npyperplan is required for PDDL experiments.\n"
            "Install with:  pip install pyperplan\n"
        )