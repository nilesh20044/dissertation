# gr_benchmark/environments/pddl_environment.py
"""
PDDL Environment for the Pereira 2020 Benchmark Dataset
=========================================================
Uses custom STRIPS parser — no pyperplan dependency.

Key design decisions vs original paper:
  - Original uses Fast Downward RPG landmark extractor
  - We use delete-relaxed BFS (equivalent for STRIPS: fact is a landmark
    iff it appears on all delete-relaxed optimal paths from init to goal)
  - Delete-relaxed BFS converges in seconds vs minutes for full BFS
  - For tabular domains: keeps full BFS path intersection (exact)
"""
from __future__ import annotations

PDDL_ENV_VERSION = "5.0-relaxed-landmarks"

import re, tarfile, tempfile
from collections import defaultdict, deque
from pathlib import Path

from gr_benchmark.core.environment import PlanningEnvironment, ActionSpace
from gr_benchmark.pddl_parser import (
    parse_domain as _parse_domain,
    parse_problem as _parse_problem,
    ground as _ground,
    GroundTask,
)


class PDDLEnvironment(PlanningEnvironment):
    """
    PlanningEnvironment over a grounded PDDL task.

    State  = frozenset of ground-fact strings
    Action = integer index into self._task.operators
    Goal   = frozenset of ground-fact strings (goal facts must be subset of state)
    """

    TIER = 2

    def __init__(self, task: GroundTask, domain_name: str = "PDDL"):
        self._task        = task
        self.domain_name  = domain_name
        self.action_space = ActionSpace(n=len(task.operators))
        self._states_cache: list | None = None

        # --- Operator index: fact → list of op indices ---
        # Only ops whose ALL preconditions intersect the current state are worth checking.
        # Index by each precondition fact → speeds up get_valid_actions 10-200×.
        self._op_by_pre: dict[str, list[int]] = defaultdict(list)
        for i, op in enumerate(task.operators):
            if op.pre:
                # index by EVERY precondition fact (small ops hit multiple buckets)
                for fact in op.pre:
                    self._op_by_pre[fact].append(i)
            else:
                # no-precondition ops always applicable — put in special bucket
                self._op_by_pre["__always__"].append(i)

        # De-duplicate: if op has 3 preconditions, it may appear 3 times
        # We'll handle this during get_valid_actions by checking applicability
        self._always_ops = list(set(self._op_by_pre.get("__always__", [])))

        # Name → index lookup for obs.dat
        self._op_by_name: dict[str, int] = {}
        for i, op in enumerate(task.operators):
            self._op_by_name[_norm(op.name)] = i

        # Plan cache: (start_id, goal_id) → plan
        self._plan_cache: dict = {}

    # ── GREnvironment ─────────────────────────────────────────────

    def get_all_states(self) -> list:
        if self._states_cache is None:
            self._states_cache = list(self._bfs_all(self._task.initial_state))
        return self._states_cache

    def get_valid_actions(self, state) -> list:
        """Return applicable action indices using precondition index."""
        s       = frozenset(state)
        seen    = set()
        result  = []

        # Always-applicable ops
        for i in self._always_ops:
            if i not in seen:
                seen.add(i); result.append(i)

        # Indexed ops — candidate if at least one precondition fact is in state
        candidates = set()
        for fact in s:
            for i in self._op_by_pre.get(fact, []):
                candidates.add(i)

        for i in candidates:
            if i not in seen and self._task.operators[i].applicable(s):
                seen.add(i); result.append(i)

        return result

    def transition(self, state, action: int) -> frozenset:
        return self._task.operators[action].apply(frozenset(state))

    def is_goal(self, state, goal) -> bool:
        return frozenset(goal) <= frozenset(state)

    def reset(self):
        return self._task.initial_state

    # ── PlanningEnvironment ────────────────────────────────────────

    def optimal_plan(self, start, goal, time_limit: float = 8.0) -> list:
        """
        BFS shortest action-index sequence from start to goal.
        Time-limited (default 8s) to avoid hanging on large state spaces.
        Uses operator index for speed.
        """
        import time
        s, g = frozenset(start), frozenset(goal)
        if g <= s:
            return []

        # Cache lookup
        ck = (frozenset(s), frozenset(g))
        if ck in self._plan_cache:
            return self._plan_cache[ck]

        q       = deque([(s, [])])
        visited = {s}
        MAX_DEPTH = 30
        t_start   = time.time()

        while q:
            if time.time() - t_start > time_limit:
                break   # give up
            state, path = q.popleft()
            if len(path) >= MAX_DEPTH:
                continue

            for i in self.get_valid_actions(state):
                nxt = self._task.operators[i].apply(state)
                if nxt in visited:
                    continue
                np = path + [i]
                if g <= nxt:
                    self._plan_cache[ck] = np
                    return np
                visited.add(nxt)
                q.append((nxt, np))

        self._plan_cache[ck] = []
        return []

    def get_landmarks(self, start, goal) -> list:
        """
        RPG-based landmark extraction — Python port of PartialLandmarkGenerator.java.

        Returns DISJUNCTIVE FACT LANDMARK SETS (frozensets of fact strings),
        matching the Java JAR's landmark representation exactly.
        Each frozenset is a set of facts that must ALL be true simultaneously
        at some point along every plan achieving the goal.
        """
        from gr_benchmark.landmark_extractor import (
            extract_landmarks, unique_landmark_sets)
        g      = frozenset(goal)
        chains = extract_landmarks(
            self._task.initial_state, g, self._task.operators)
        lm_sets = list(unique_landmark_sets(chains))
        if g not in lm_sets:
            lm_sets.append(g)
        return lm_sets


    def _relaxed_bfs_len(self, start: frozenset, goal: frozenset,
                          max_states: int = 2000) -> int:
        """
        Find length of shortest delete-relaxed plan.
        Returns -1 if goal not found within max_states expansions.
        Capped to prevent hanging on large PDDL state spaces.
        Original Java uses RPG (polynomial) — we use capped BFS as approximation.
        """
        if goal <= start:
            return 0
        q       = deque([(start, 0)])
        visited = {start}
        ops     = self._task.operators
        expanded = 0

        while q:
            if expanded >= max_states:
                return -1   # give up — fall back to goal facts as landmarks
            state, depth = q.popleft()
            expanded += 1
            for i in self.get_valid_actions(state):
                nxt = state | ops[i].add   # relaxed: no delete
                if goal <= nxt:
                    return depth + 1
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
        return -1

    def _relaxed_all_paths(self, start: frozenset, goal: frozenset,
                            opt_len: int, max_paths: int = 100) -> list[set]:
        """
        DFS to collect all delete-relaxed paths of exactly opt_len steps.
        Each path is stored as a set of states (for intersection).
        """
        results = []
        ops     = self._task.operators

        def dfs(state, depth, path_states):
            if len(results) >= max_paths:
                return
            if depth == opt_len:
                if goal <= state:
                    results.append(set(path_states))
                return
            for i in self.get_valid_actions(state):
                nxt = state | ops[i].add   # relaxed
                if nxt not in path_states:
                    path_states.add(nxt)
                    dfs(nxt, depth + 1, path_states)
                    path_states.discard(nxt)

        dfs(start, 0, {start})
        return results

    @property
    def initial_state(self) -> frozenset:
        return self._task.initial_state

    def action_name(self, action: int) -> str:
        return self._task.operators[action].name

    def op_idx_from_obs(self, obs_line: str) -> int | None:
        """Map one obs.dat action string to operator index."""
        key = _norm(obs_line)
        if key in self._op_by_name:
            return self._op_by_name[key]
        bare = obs_line.strip().strip("()")
        return self._op_by_name.get(_norm(bare))

    def _bfs_all(self, init, cap: int = 50_000) -> set:
        """Full BFS to enumerate all reachable states (used for get_all_states)."""
        visited = {init}
        q       = deque([init])
        while q and len(visited) < cap:
            state = q.popleft()
            for i in self.get_valid_actions(state):
                nxt = self._task.operators[i].apply(state)
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        return visited


# ── Dataset loaders ────────────────────────────────────────────────

def load_pddl_problem(tar_path: str) -> tuple:
    """
    Load one .tar.bz2 problem from the Pereira 2020 dataset.

    Returns (env, init_state, true_goal, goal_set, obs_actions, obs_pct)
    """
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar_path, "r:bz2") as tf:
            tf.extractall(tmp)

        domain_f = _find(tmp, "domain.pddl")
        prob_f   = _find(tmp, "template.pddl")
        hyps_f   = _find(tmp, "hyps.dat")
        obs_f    = _find(tmp, "obs.dat")
        real_f   = _find(tmp, "real_hyp.dat")

        for name, path in [("domain.pddl", domain_f), ("template.pddl", prob_f),
                            ("hyps.dat", hyps_f), ("obs.dat", obs_f),
                            ("real_hyp.dat", real_f)]:
            if not path:
                raise FileNotFoundError(f"{name} not found in {tar_path}")

        domain_text = open(domain_f, encoding="utf-8", errors="replace").read()
        prob_text   = open(prob_f,   encoding="utf-8", errors="replace").read()
        hyps_text   = open(hyps_f,   encoding="utf-8", errors="replace").read()
        obs_text    = open(obs_f,    encoding="utf-8", errors="replace").read()
        real_text   = open(real_f,   encoding="utf-8", errors="replace").read()

    # Remove <HYPOTHESIS> placeholder — Recognizer.java replaces with empty string.
    # template.pddl is used for INITIAL STATE only; goals come from hyps.dat.
    # This creates (:goal (and )) which is trivially true — correct behavior.
    prob_text = prob_text.replace("<HYPOTHESIS>", "")

    # Parse and ground
    domain_parsed = _parse_domain(domain_text)
    prob_parsed   = _parse_problem(prob_text)
    task          = _ground(domain_parsed, prob_parsed)

    env = PDDLEnvironment(task, domain_name=Path(tar_path).parent.name)

    goal_set  = _parse_goals(hyps_text, task.facts)
    true_goal = _parse_goals(real_text,  task.facts)
    true_goal = true_goal[0] if true_goal else (goal_set[0] if goal_set else frozenset())

    obs_actions = [l.strip() for l in obs_text.splitlines() if l.strip()]
    obs_pct     = _infer_obs_pct(tar_path)

    return env, task.initial_state, true_goal, goal_set, obs_actions, obs_pct


def load_domain_dir(domain_dir: str, max_problems: int = None) -> list[dict]:
    domain_path = Path(domain_dir)
    tar_files   = sorted(domain_path.rglob("*.tar.bz2"))
    if max_problems:
        tar_files = tar_files[:max_problems]
    problems = []
    for tar in tar_files:
        try:
            env, init, true_goal, goal_set, obs_actions, obs_pct = \
                load_pddl_problem(str(tar))
            problems.append({"tar_path": str(tar), "obs_pct": obs_pct,
                              "env": env, "init": init, "true_goal": true_goal,
                              "goal_set": goal_set, "obs_actions": obs_actions})
        except Exception:
            pass
    return problems


def simulate_observations(env: PDDLEnvironment, init, obs_actions: list) -> list:
    """Replay obs.dat actions → list of (state, action_idx, next_state)."""
    state  = frozenset(init)
    result = []
    for obs_str in obs_actions:
        idx = env.op_idx_from_obs(obs_str)
        if idx is None:
            continue
        nxt = env.transition(state, idx)
        result.append((state, idx, nxt))
        state = nxt
    return result


# ── Helpers ────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return s.strip().lower().replace(" ", "").replace("(", "").replace(")", "")


def _find(root: str, name: str) -> str | None:
    for p in Path(root).rglob(name):
        return str(p)
    return None


def _parse_goals(text: str, task_facts: frozenset) -> list[frozenset]:
    """Parse hyps.dat / real_hyp.dat into list of frozensets of task fact strings."""
    fact_lookup = {_norm(f): f for f in task_facts}
    goals = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        raw     = re.findall(r'\([^()]+\)', line)
        matched = frozenset(fact_lookup[_norm(r)] for r in raw if _norm(r) in fact_lookup)
        if matched:
            goals.append(matched)
        else:
            # Fallback: use normalised strings — may differ in capitalisation
            goals.append(frozenset(_norm(r) for r in raw))
    return goals


def _infer_obs_pct(tar_path: str) -> float:
    p = Path(tar_path)
    try:
        return int(p.parent.name) / 100.0
    except ValueError:
        m = re.search(r'_(\d+)_\d+$', p.stem)
        return int(m.group(1)) / 100.0 if m else 1.0