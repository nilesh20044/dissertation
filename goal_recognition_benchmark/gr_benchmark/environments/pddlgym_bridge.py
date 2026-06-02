# gr_benchmark/environments/pddlgym_bridge.py
"""
PDDLGym Bridge — wraps PDDLGym environments into the GR benchmark interface.

Key design:
  - States stored as sorted tuple-of-strings keys (hashable, comparable)
  - Actual PDDLGym obs objects cached in _obs_store for transitions
  - Plans and landmarks cached in _plan_cache / _landmark_cache
  - warm_cache() pre-computes all BFS before experiments begin

PDDLGym uses legacy 'gym' (unmaintained) — warnings suppressed here.
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gym")
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
warnings.filterwarnings("ignore", message=".*upgrade to Gymnasium.*")

from collections import deque
from gr_benchmark.core.environment import PlanningEnvironment


def _check_pddlgym():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pddlgym
            import gym as _old_gym
        return pddlgym, _old_gym
    except ImportError:
        raise ImportError(
            "PDDLGym is required for PDDL domains.\n"
            "Install with: pip install pddlgym pyyaml\n"
            "See: https://github.com/tomsilver/pddlgym"
        )


class PDDLGymBridge(PlanningEnvironment):
    """
    Bridges a PDDLGym environment into the GR benchmark interface.

    States are represented as sorted tuples of literal strings — hashable
    and comparable. The actual PDDLGym observation objects are cached in
    _obs_store so transitions can be executed correctly.

    All BFS results (plans, landmarks) are cached — call warm_cache()
    before running experiments to amortise upfront cost.
    """

    def __init__(self, pddlgym_env, max_states: int = 1000):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _check_pddlgym()
        self._env       = pddlgym_env
        self.max_states = max_states

        self._obs_store:      dict = {}   # key -> PDDLGym obs object
        self._actions:        list = []   # int -> PDDLGym action object
        self._action_map:     dict = {}   # action obj -> int
        self._plan_cache:     dict = {}   # (start_key, goal_key) -> plan
        self._landmark_cache: dict = {}   # (start_key, goal_key) -> landmarks
        self._all_states_cache = None

        self._init_env()

    # ------------------------------------------------------------------ #
    #  Initialisation                                                      #
    # ------------------------------------------------------------------ #

    def _init_env(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs, _ = self._env.reset()
        key = self._obs_to_key(obs)
        self._obs_store[key] = obs
        self._rebuild_actions(obs)

    def _rebuild_actions(self, obs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            all_actions = sorted(
                self._env.action_space.all_ground_literals(obs), key=str
            )
        self._actions    = all_actions
        self._action_map = {a: i for i, a in enumerate(all_actions)}

    # ------------------------------------------------------------------ #
    #  State conversion                                                    #
    # ------------------------------------------------------------------ #

    def _obs_to_key(self, obs) -> tuple:
        return tuple(sorted(str(lit) for lit in obs.literals))

    def _key_to_obs(self, key: tuple):
        return self._obs_store.get(key)

    # ------------------------------------------------------------------ #
    #  GREnvironment interface                                             #
    # ------------------------------------------------------------------ #

    def get_all_states(self) -> list:
        if self._all_states_cache is not None:
            return self._all_states_cache

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            init_obs, _ = self._env.reset()

        init_key = self._obs_to_key(init_obs)
        self._obs_store[init_key] = init_obs

        visited = {init_key}
        queue   = deque([init_key])
        states  = [init_key]

        while queue and len(states) < self.max_states:
            key = queue.popleft()
            obs = self._key_to_obs(key)
            if obs is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                valid_actions = list(self._env.action_space.all_ground_literals(obs))
            for action in valid_actions:
                next_key = self._try_step(obs, action)
                if next_key is not None and next_key not in visited:
                    visited.add(next_key)
                    states.append(next_key)
                    queue.append(next_key)

        self._all_states_cache = states
        return states

    def get_valid_actions(self, state) -> list:
        obs = self._key_to_obs(state) if isinstance(state, tuple) else state
        if obs is None:
            return list(range(len(self._actions)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                valid = list(self._env.action_space.all_ground_literals(obs))
                return [self._action_map[a] for a in valid if a in self._action_map]
            except Exception:
                return list(range(len(self._actions)))

    def transition(self, state, action: int):
        obs = self._key_to_obs(state) if isinstance(state, tuple) else state
        if obs is None or action >= len(self._actions):
            return state
        act      = self._actions[action]
        next_key = self._try_step(obs, act)
        return next_key if next_key is not None else state

    def _try_step(self, obs, action) -> tuple:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._env.set_state(obs)
                next_obs, _, done, _, _ = self._env.step(action)
            next_key = self._obs_to_key(next_obs)
            self._obs_store[next_key] = next_obs
            return next_key
        except Exception:
            return None

    def is_goal(self, state, goal) -> bool:
        state_set = set(state) if isinstance(state, tuple) else set(self._obs_to_key(state))
        goal_set  = set(goal)  if isinstance(goal,  tuple) else set(self._obs_to_key(goal))
        return goal_set.issubset(state_set)

    def reset(self, **kwargs):
        """Gymnasium-style reset — needed by graql.py training loop."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs, info = self._env.reset()
        key = self._obs_to_key(obs)
        self._obs_store[key] = obs
        self._rebuild_actions(obs)
        return key, info

    def step(self, action: int):
        """Gymnasium-style step — needed by graql.py training loop."""
        if action >= len(self._actions):
            action = 0
        act = self._actions[action]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs, reward, terminated, truncated, info = self._env.step(act)
        key = self._obs_to_key(obs)
        self._obs_store[key] = obs
        return key, reward, terminated, truncated, info

    def get_reward(self, state, goal) -> float:
        """Reward = 1 if goal reached, else 0."""
        return 1.0 if self.is_goal(state, goal) else 0.0

    def action_name(self, action: int) -> str:
        if 0 <= action < len(self._actions):
            return str(self._actions[action])
        return str(action)

    def state_name(self, state) -> str:
        if isinstance(state, tuple):
            return "{" + ", ".join(state[:3]) + ("..." if len(state) > 3 else "") + "}"
        return str(state)

    # ------------------------------------------------------------------ #
    #  PlanningEnvironment interface — with caching                       #
    # ------------------------------------------------------------------ #

    def optimal_plan(self, start, goal) -> list:
        """BFS shortest plan — result cached for (start, goal) pair."""
        start_key = start if isinstance(start, tuple) else self._obs_to_key(start)
        goal_key  = goal  if isinstance(goal,  tuple) else self._obs_to_key(goal)
        cache_key = (start_key, goal_key)
        if cache_key not in self._plan_cache:
            self._plan_cache[cache_key] = self._bfs_plan(start_key, goal_key)
        return self._plan_cache[cache_key]

    def get_landmarks(self, start, goal) -> list:
        """Landmarks on all optimal paths — result cached for (start, goal) pair."""
        start_key = start if isinstance(start, tuple) else self._obs_to_key(start)
        goal_key  = goal  if isinstance(goal,  tuple) else self._obs_to_key(goal)
        cache_key = (start_key, goal_key)
        if cache_key not in self._landmark_cache:
            self._landmark_cache[cache_key] = self._compute_landmarks(start_key, goal_key)
        return self._landmark_cache[cache_key]

    def _bfs_plan(self, start_key, goal_key) -> list:
        if self.is_goal(start_key, goal_key):
            return []
        queue   = deque([(start_key, [])])
        visited = {start_key}
        while queue:
            state, path = queue.popleft()
            for action in self.get_valid_actions(state):
                nxt = self.transition(state, action)
                if nxt not in visited:
                    new_path = path + [action]
                    if self.is_goal(nxt, goal_key):
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return []

    def _compute_landmarks(self, start_key, goal_key) -> list:
        optimal_len = len(self.optimal_plan(start_key, goal_key))
        if optimal_len == 0:
            return [goal_key]
        all_paths = self._all_paths_within(start_key, goal_key, optimal_len + 1)
        if not all_paths:
            return [goal_key]
        path_sets = [set(p) for p in all_paths]
        landmarks = path_sets[0].intersection(*path_sets[1:])
        landmarks.add(goal_key)
        landmarks.add(start_key)
        return list(landmarks)

    def _all_paths_within(self, start, goal, max_len, max_paths=100):
        results = []
        def dfs(state, path, visited):
            if len(results) >= max_paths:
                return
            if self.is_goal(state, goal):
                results.append(path[:])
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

    # ------------------------------------------------------------------ #
    #  Cache warming                                                       #
    # ------------------------------------------------------------------ #

    def warm_cache(self, start, goal_set: list) -> None:
        """
        Pre-compute and cache all plans and landmarks before experiments.

        For PDDLGym domains, BFS over the state space takes ~2-5 seconds
        per (start, goal) pair. Calling warm_cache() once before running
        experiments amortises this cost — subsequent calls return instantly
        from cache, reducing per-recognition runtime from ~2000ms to <5ms.

        Call this after building the goal set and before ExperimentRunner.run().
        """
        print(f"  Warming PDDLGym cache for {len(goal_set)} goals...", end=" ", flush=True)
        for goal in goal_set:
            self.optimal_plan(start, goal)
            self.get_landmarks(start, goal)
        print(f"done ({len(self._plan_cache)} plans, {len(self._landmark_cache)} landmark sets cached)")


# ------------------------------------------------------------------ #
#  Factory functions                                                   #
# ------------------------------------------------------------------ #

def make_pddlgym_env(env_name: str, max_states: int = 500) -> PDDLGymBridge:
    """Generic factory for any PDDLGym environment."""
    _, old_gym = _check_pddlgym()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = old_gym.make(env_name)
    return PDDLGymBridge(env, max_states=max_states)


def make_pddlgym_blocks() -> PDDLGymBridge:
    """Blocks World — same domain as Pereira et al. 2020 (Paper 1)."""
    return make_pddlgym_env("PDDLEnvBlocks-v0", max_states=500)


def make_pddlgym_depot() -> PDDLGymBridge:
    """Depot domain — used in Papers 1 and 2."""
    return make_pddlgym_env("PDDLEnvDepot-v0", max_states=1000)

# ============================================================
# ADD THESE FUNCTIONS to gr_benchmark/environments/pddlgym_bridge.py
# Paste at the BOTTOM of the file (after existing make_* functions)
# ============================================================

def make_pddlgym_hanoi():
    """
    PDDLGym Hanoi domain.
    Used in Amado et al. AAAI-22 Table 1 experiments.
    Sequential structure — no shortcuts, strongly discriminative plans.
    """
    return make_pddlgym_env("PDDLEnvHanoi-v0", max_states=500)


def make_pddlgym_skgrid():
    """
    PDDLGym SkGrid domain (grid navigation in PDDL).
    Used in Amado et al. AAAI-22 Table 1 experiments.
    Many equal-optimal paths — hardest for DivPoint measure.
    """
    # Try common PDDLGym names for the grid domain
    for name in ["PDDLEnvSkGrid-v0", "PDDLEnvGrid-v0", "PDDLEnvNavigate-v0"]:
        try:
            return make_pddlgym_env(name, max_states=200)
        except Exception:
            continue
    raise RuntimeError(
        "SkGrid not found. Available domains: " + str(list_pddlgym_envs())
    )


def make_pddlgym_depot():
    """PDDLGym Depot domain."""
    return make_pddlgym_env("PDDLEnvDepot-v0", max_states=1000)


def list_pddlgym_envs() -> list:
    """List all available PDDLGym environment names."""
    _, old_gym = _check_pddlgym()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sorted(e for e in old_gym.envs.registry.keys() if "PDDL" in e)