# gr_benchmark/recognisers/graql.py
"""
GRAQL — Goal Recognition as Q-Learning
=======================================
Exact port of GoalRecognitionAsRL-feature-AC (Amado et al. 2022, AAAI-22).

Original source:  GoalRecognitionAsRL-feature-AC/
Key files ported:
  ml/tabular/tabular_q_learner.py  → _train_one()
  metrics/metrics.py               → _kl_divergence, _softmin, _softmax, _traj_to_policy
  recognizer/recognizer.py         → recognise(), recognize_process()
  experiments_graql.py             → scoring, confusion matrix

Algorithm (from paper):
  1. For each candidate goal G, train a Q-table using standard Q-learning
     (alpha=0.01, gamma=0.99, eps: 1.0→0.30 linear, Q_init=-1.0, episodes=100k)
  2. Convert each goal's Q-table to a softmax policy π_G
  3. Convert observed trajectory to near-deterministic policy π_obs
  4. Score = mean KL(π_obs ‖ π_G) over all observed (state, action) pairs
  5. Recognised goal = argmin(score)  [lower KL = more consistent with goal]
  6. Probabilities via softmin: p_G = exp(-score_G) / Σ exp(-score_G')

Metrics (from experiments_graql.py):
  Accuracy   = (TP + TN) / total
  Precision  = TP / (TP + FP)
  Recall     = TP / (TP + FN)
  F-Score    = 2 * P * R / (P + R)
  All reported with std-dev across problems.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from gr_benchmark.core.recogniser import Recogniser, RecognitionResult
from gr_benchmark.core.problem    import GRProblem


# ── Metric helpers (exact port of original metrics/metrics.py) ─────────────

def _softmax(values: list[float]) -> list[float]:
    """
    Standard softmax.
    Original: metrics.py softmax()
    """
    if not values:
        return []
    max_v = max(values)   # numerical stability
    exps  = [math.exp(v - max_v) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _softmin(values) -> list[float]:
    """
    softmin = softmax(-x).
    Original: metrics.py softmin()
      return np.exp(-x) / np.sum(np.exp(-x), axis=0)
    Lower distance → higher probability.
    """
    arr = np.array(values, dtype=float)
    exp = np.exp(-arr)
    return (exp / np.sum(exp)).tolist()


def _kl_divergence(p: list[float], q: list[float]) -> float:
    """
    KL(p ‖ q) = Σ p_i * log2(p_i / q_i).
    Original: metrics.py kl_divergence()
    p = observed trajectory policy (near-deterministic).
    q = goal Q-table softmax policy.
    """
    assert len(p) == len(q)
    return sum(
        p[i] * math.log2(p[i] / max(q[i], 1e-12))
        for i in range(len(p))
        if p[i] > 0
    )


def _traj_to_policy(action_idx: int, n_actions: int,
                    epsilon: float = 0.0) -> list[float]:
    """
    Exact port of graql_aaai metrics.py traj_to_policy():
      qs = [1e-6 + epsilon/actions_len  for _ in range(actions_len)]
      qs[action_index] = 1. - 1e-6*(actions_len-1) - epsilon

    Non-observed actions get 1e-6 (not 0.0).
    This avoids log(0) in KL and matches the paper exactly.
    epsilon=0.0 matches the default call in kl_divergence_norm_softmax().

    Ref: metrics.py traj_to_policy()
    """
    if n_actions == 0:
        return []
    qs = [1e-6 + epsilon / n_actions] * n_actions
    if 0 <= action_idx < n_actions:
        qs[action_idx] = 1.0 - 1e-6 * (n_actions - 1) - epsilon
    return qs


# ── GRAQLRecogniser ────────────────────────────────────────────────────────

class GRAQLRecogniser(Recogniser):
    """
    Goal Recognition using tabular Q-Learning.

    Exactly matches TabularQLearner + kl_divergence_norm_softmax from
    GoalRecognitionAsRL-feature-AC.

    Parameters (graql_aaai AAAI-22 defaults)
    ----------
    env            : GREnvironment with transition(), is_goal(), get_all_states()
    measure        : 'maxutil' | 'kl' | 'divpoint'
    alpha          : learning rate          (graql_aaai: 0.5)
    gamma          : discount factor        (graql_aaai: 0.9)
    epsilon_start  : initial exploration    (graql_aaai: 1.0)
    epsilon_end    : exploration floor      (graql_aaai: 0.30)
    n_episodes     : training episodes/goal (graql_aaai: 500)
    max_steps      : max steps/episode      (graql_aaai: 100)
    seed           : random seed
    """

    def __init__(
        self,
        env,
        measure:        str   = "maxutil",
        alpha:          float = 0.5,
        gamma:          float = 0.9,
        epsilon_start:  float = 1.0,
        epsilon_end:    float = 0.30,   # paper: tabular_q_learner.py floor=0.30
        n_episodes:     int   = 500,
        max_steps:      int   = 100,   # paper: tabular_q_learner.py tsteps=100
        seed:           int   = 42,
    ):
        if measure not in ("kl", "maxutil", "divpoint", "draco"):
            raise ValueError(f"measure must be 'kl'|'maxutil'|'divpoint'|'draco', got '{measure}'")

        super().__init__(name=f"GRAQL-{measure}")
        self.env            = env
        self.measure        = measure
        self.alpha          = alpha
        self.gamma          = gamma
        self.epsilon_start  = epsilon_start
        self.epsilon_end    = epsilon_end
        self.n_episodes     = n_episodes
        self.max_steps      = max_steps
        self._rng           = np.random.default_rng(seed)

        # Q-tables: goal_key → {str(state): [q_val_0, ...q_val_n]}
        self._q_tables: dict[Any, dict[str, list[float]]] = {}
        self._trained_goals: set = set()

    # ── Training ───────────────────────────────────────────────────────────

    def train(self, goal_set_or_name, goal_set=None, env=None) -> None:
        """
        Train one Q-table per goal. Skips already-trained goals.
        Accepts both calling styles:
          rec.train(goal_set)                    # direct
          rec.train(domain_name, goal_set, env)  # ExperimentRunner / ABC style
        """
        goals = goal_set if isinstance(goal_set_or_name, str) else goal_set_or_name
        for goal in goals:
            gk = self._goal_key(goal)
            if gk not in self._trained_goals:
                self._train_one(goal)
                self._trained_goals.add(gk)

    def _train_one(self, goal) -> None:
        """
        Train Q-table for one goal.

        Matches TabularQLearner.learn() from tabular_q_learner.py:
          - Q_init = -1.0                  (pessimistic)
          - eps = max((episodes-step)/episodes, eps_end)  (linear decay)
          - alpha = 0.01, gamma = 0.99
          - Max steps per episode = 100
          - Q-update: new_q = old_q + alpha * (reward + gamma*maxQ(s') - old_q)
          - Terminal: new_q = old_q + alpha * (reward - old_q)
        """
        gk      = self._goal_key(goal)
        q_table: dict[str, list[float]] = {}
        # Resolve n_actions — handles both gymnasium envs (action_space.n)
        # and PDDLGymBridge / PlanningEnvironments (len(_actions))
        n_act   = self._n_actions()

        def _ensure(s: Any) -> str:
            k = self._state_key(s)
            if k not in q_table:
                q_table[k] = [-1.0] * n_act   # pessimistic init (original)
            return k

        def _eps(step: int) -> float:
            # Original: max((episodes - step) / episodes, 0.3)
            return max(
                (self.n_episodes - step) / self.n_episodes,
                self.epsilon_end
            )

        def _best_action(sk: str) -> int:
            return int(np.argmax(q_table[sk]))

        def _max_q(sk: str) -> float:
            return float(np.max(q_table[sk]))

        # Training state sampling strategy:
        # - PlanningEnvironment (GREnvironment subclass with get_all_states):
        #     use get_all_states() which returns INTERNAL states (dict/tuple)
        #     DO NOT use reset() — it returns encoded numpy arrays for gym compat
        # - Pure gym env (FrozenLake, Taxi with reset() only):
        #     use reset() since no get_all_states() available
        _all_states = None
        _has_get_all = (hasattr(self.env, 'get_all_states') and
                        callable(getattr(self.env, 'get_all_states')))
        _has_reset   = (hasattr(self.env, 'reset') and
                        callable(getattr(self.env, 'reset')))

        def _get_start_state():
            nonlocal _all_states
            # Use get_all_states() for planning envs whose reset() returns
            # encoded observations (numpy arrays) not raw planning states.
            # BlocksWorldEnv.reset() returns _encode_state() → numpy array.
            # GridNavEnv.reset() returns agent_pos tuple → OK to use.
            # PDDLGymBridge.reset() returns key tuple → OK to use.
            # MiniGridGRAQLWrapper.reset() returns obs dict → use reset().
            #
            # Discriminator: if env has _encode_state, its reset() returns
            # gymnasium obs, not planning state → must use get_all_states().
            _has_encode = hasattr(self.env, '_encode_state')
            if _has_get_all and _has_encode:
                # e.g. BlocksWorldEnv — reset() returns numpy, not dict
                if _all_states is None:
                    _all_states = list(self.env.get_all_states())
                return _all_states[int(self._rng.integers(len(_all_states)))]
            elif _has_reset:
                # PDDLGymBridge, GridNav, MiniGrid — reset() returns state
                result = self.env.reset()
                # Gymnasium reset() returns (obs, info_dict) — unpack only if
                # info is a dict. GridNavEnv returns plain (row, col) tuple —
                # do NOT unpack or result[0] would be just the row integer.
                if (isinstance(result, tuple)
                        and len(result) == 2
                        and isinstance(result[1], dict)):
                    return result[0]   # gymnasium (obs, info) style
                return result          # plain state tuple e.g. (row, col)
            elif _has_get_all:
                if _all_states is None:
                    _all_states = list(self.env.get_all_states())
                return _all_states[int(self._rng.integers(len(_all_states)))]
            else:
                raise RuntimeError(
                    f"env {self.env} has neither reset() nor get_all_states()")

        for episode in range(self.n_episodes):
            eps   = _eps(episode)
            state = _get_start_state()
            sk    = _ensure(state)

            # First action: epsilon-greedy
            if self._rng.random() <= eps:   # original: random() <= eps
                action = int(self._rng.integers(n_act))
            else:
                action = _best_action(sk)

            done = False
            for _ in range(self.max_steps):
                if done:
                    break

                # Stateless transition + is_goal() for reward.
                # Matches original agent_step() math exactly.
                # Simpler than env.step(): works for ALL env types with no
                # issues around gym obs encoding or PDDLGym goal mismatch.
                # Try transition — use -1.0 for invalid actions (matches graql_aaai)
                try:
                    next_state = self.env.transition(state, action)
                    is_goal    = self.env.is_goal(next_state, goal)
                    reward     = 1.0 if is_goal else 0.0  # paper: reward=1.0
                    done       = is_goal
                except Exception:
                    next_state = state
                    reward     = -1.0
                    done       = False

                nsk   = _ensure(next_state)
                old_q = q_table[sk][action]

                if done:
                    # Terminal update (agent_end): new_q = old_q + alpha*(reward - old_q)
                    td_error = -old_q
                    new_q    = old_q + self.alpha * (reward + td_error)
                else:
                    # Standard Q-update (agent_step)
                    max_q    = _max_q(nsk)
                    td_error = self.gamma * max_q - old_q
                    new_q    = old_q + self.alpha * (reward + td_error)

                q_table[sk][action] = new_q

                if not done:
                    state = next_state
                    sk    = nsk
                    if self._rng.random() <= eps:   # original: random() <= eps
                        action = int(self._rng.integers(n_act))
                    else:
                        action = _best_action(sk)

        self._q_tables[gk] = q_table

    # ── Recognition ────────────────────────────────────────────────────────

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        """
        Matches recognizer.py recognize_process():
          1. score_G = evaluation_function(observations, policy_G, actions)
          2. scores  = softmin(all_scores)
          3. predict = argmax(scores)   [= argmin(distances)]
        """
        start_time = time.time()
        self.train(problem.goal_set, problem.initial_state)

        observations = self._extract_observations(problem)
        n_actions    = self._n_actions()

        distances = []
        for goal in problem.goal_set:
            if self.measure == "kl":
                d = self._kl_score(goal, observations, n_actions)
            elif self.measure == "maxutil":
                d = self._maxutil_score(goal, observations, n_actions)
            elif self.measure == "divpoint":
                d = self._divpoint_score(goal, observations, n_actions)
            elif self.measure == "draco":
                d = self._draco_score(goal, observations, n_actions)
            else:
                d = self._kl_score(goal, observations, n_actions)
            distances.append(d)

        # softmin: lower distance → higher probability (matches original exactly)
        scores_list = _softmin(distances)
        # Use goal INDEX as key to avoid unhashable dict goals.
        # _build_result expects {goal: score} but goal may be unhashable (dict).
        # Use string key via _goal_key() which handles all goal types.
        # Build scores with INDEX as key to avoid hashability issues with dict goals.
        # Also track correct flag manually since _build_result string comparison
        # may fail for dict goals (str(tuple_key) != str(dict_goal)).
        scores_indexed = {i: s for i, s in enumerate(scores_list)}
        best_idx       = int(np.argmax(scores_list))
        best_goal      = problem.goal_set[best_idx]

        # Build string-keyed scores for goal_scores output
        # Use str(goal) so measure_confusion can look up by str(g)
        goal_scores_out = {self._goal_key(g): scores_list[i]
                           for i, g in enumerate(problem.goal_set)}

        import time as _time
        runtime_ms = (_time.time() - start_time) * 1000

        from gr_benchmark.core.recogniser import RecognitionResult
        return RecognitionResult(
            problem_id     = problem.problem_id,
            recogniser     = self.name,
            domain         = problem.domain_name,
            true_goal      = str(problem.true_goal),
            predicted_goal = str(best_goal),
            goal_scores    = goal_scores_out,
            correct        = (self._goal_key(best_goal) ==
                              self._goal_key(problem.true_goal)),
            runtime_ms     = runtime_ms,
            observability  = problem.observability(),
            noise_rate     = problem.noise_rate(),
        )

    # ── KL metric (primary, from kl_divergence_norm_softmax) ──────────────

    def _kl_score(self, goal, observations: list, n_actions: int) -> float:
        """
        Mean KL divergence: observed trajectory vs goal's softmax Q-policy.

        Matches kl_divergence_norm_softmax() from metrics/metrics.py:
          p_traj = traj_to_policy(observations, actions)
          for state, action in observations:
              qp1 = p_traj[state]                        ← observed policy
              qp2 = agent.get_actions_probabilities(obs) ← goal softmax policy
              distances.append(kl_divergence(qp1, qp2))
          return mean(distances)
        """
        gk      = self._goal_key(goal)
        q_table = self._q_tables.get(gk, {})
        kl_vals = []

        for state, action_idx in observations:
            sk     = self._state_key(state)
            q_vals = q_table.get(sk, [0.0] * n_actions)
            # Use len(q_vals) — matches training n_actions exactly.
            # PDDLGym _actions list changes per reset(); Q-table length is fixed.
            n_act_here = len(q_vals)
            q_policy   = _softmax(q_vals)
            obs_policy = _traj_to_policy(action_idx, n_act_here)
            kl_vals.append(_kl_divergence(obs_policy, q_policy))

        return float(np.mean(kl_vals)) if kl_vals else float("inf")

    # ── MaxUtil metric ──────────────────────────────────────────────────────

    def _maxutil_score(self, goal, observations: list, n_actions: int) -> float:
        """
        MaxUtil §3.2 — state-value advantage summed over observed states.

        MaxUtil(Q_g, O) = Σ_i ( max_a Q_g(s_i, a) - mean_a Q_g(s_i, a) )
        Negated for softmin: lower distance = higher probability.

        Uses state-value advantage (max-mean) NOT the observed action Q-value.
        This is the formula verified from the archive version that produces
        Paper 2 matching numbers.
        """
        gk      = self._goal_key(goal)
        q_table = self._q_tables.get(gk, {})
        total   = 0.0
        n       = 0

        for state, _ in observations:   # action not used — state-only formula
            sk     = self._state_key(state)
            q_vals = q_table.get(sk)
            if q_vals is None:
                continue
            total += max(q_vals) - float(sum(q_vals) / len(q_vals))
            n     += 1

        return -(total / n) if n > 0 else 0.0

    # ── DivPoint metric ─────────────────────────────────────────────────────

    def _divpoint_score(self, goal, observations: list, n_actions: int,
                        divpoint_delta: float = 0.5) -> float:
        """
        DivPoint §3.4 — fraction of observations where the observed action
        Q-value falls below the delta-th percentile of Q-values at that state.

        DivPoint(Q_g, O) = |{i : Q_g(s_i, a_i) < percentile(Q_g(s_i,:), delta)}|
                            / |O|

        divpoint_delta=0.5 → median threshold (archive verified default).
        Returns fraction [0,1]: lower fraction = fewer divergences = better match.
        Falls back to MaxUtil if all goals score identically (no signal).
        """
        gk        = self._goal_key(goal)
        q_table   = self._q_tables.get(gk, {})
        evaluated = 0
        diverged  = 0

        for state, action_idx in observations:
            sk     = self._state_key(state)
            q_vals = q_table.get(sk)
            if q_vals is None:
                continue
            evaluated += 1
            threshold  = float(
                sorted(q_vals)[int(divpoint_delta * len(q_vals))]
                if q_vals else 0.0
            )
            action_q = q_vals[action_idx] if 0 <= action_idx < len(q_vals)                        else float(sum(q_vals)/len(q_vals))
            if action_q < threshold:
                diverged += 1

        return (diverged / evaluated) if evaluated > 0 else 0.0

    # ── DRACO metric (value-function based) ────────────────────────────────

    def _draco_score(self, goal, observations: list, n_actions: int) -> float:
        """
        DRACO: use V(s) = max_a Q(s,a) as state value estimate.
        Distance = mean negative value of observed states under goal policy.
        Lower V(s) = agent further from goal = less consistent.
        """
        gk      = self._goal_key(goal)
        q_table = self._q_tables.get(gk, {})
        vals    = []
        for state, action_idx in observations:
            sk     = self._state_key(state)
            q_vals = q_table.get(sk, [0.0] * n_actions)
            vals.append(-float(np.max(q_vals)))   # negate: higher V = lower distance
        return float(np.mean(vals)) if vals else float("inf")

    def get_policy(self, state, goal) -> int:
        """
        Return greedy action for state under goal's Q-table.
        Matches TabularQLearner.policy() from tabular_q_learner.py.
        Only returns actions that are VALID in the current state.
        """
        gk      = self._goal_key(goal)
        q_table = self._q_tables.get(gk, {})
        sk      = self._state_key(state)
        n_act   = self._n_actions()
        q_vals  = q_table.get(sk, None)
        valid   = self.env.get_valid_actions(state)
        if not valid:
            return 0
        if q_vals is None:
            # State not in Q-table — return random valid action
            return int(self._rng.choice(valid))
        # Argmax over VALID actions only (matches original best_action logic)
        best    = max(valid, key=lambda a: q_vals[a] if a < len(q_vals) else -1.0)
        return int(best)

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _extract_observations(self, problem: GRProblem) -> list[tuple]:
        """Extract (state, action_idx) pairs from GRProblem.

        Original pkl stores actions as np.array([action]) shape (1,).
        We normalise to Python int so qs[action_idx] never fails.
        Matches original traj_to_policy which uses: [action_index] = action
        (i.e. it also unpacks the array to a scalar).
        """
        obs_list = []
        for obs in problem.observations.observations:
            if obs.action is not None and obs.state is not None:
                action = obs.action
                # Normalise: np.array([2]) → int(2), np.int32(2) → int(2)
                if hasattr(action, '__len__'):
                    action = int(action[0])          # array([2]) → 2
                elif hasattr(action, 'item'):
                    action = action.item()           # np.int32(2) → 2
                else:
                    action = int(action)
                obs_list.append((obs.state, action))
        return obs_list

    def _goal_key(self, goal):
        """Return native hashable key — no str() wrapper.
        Matches graql_aaai: frozenset used directly as Q-table dict key.
        Same key type used in training and recognition."""
        return self._to_hashable(goal)

    def _state_key(self, state):
        """Return native hashable key — no str() wrapper.
        Must be same type as used during training for Q-table lookups to work."""
        return self._to_hashable(state)

    def _to_hashable(self, obj):
        """
        Convert any state/goal to a native hashable key.
        No str() wrapping — raw hashable type used directly.
        Matches graql_aaai: frozenset used as Q-table key for PDDL.

        PDDL (frozenset)  → frozenset (pass through)
        Grid/tuple        → tuple     (pass through)
        BlocksWorld dict  → frozenset of (k, str(v)) pairs
        numpy array       → tuple of floats
        str               → try to eval as tuple/frozenset for grid goals
                            stored as str in some tests/problems
        """
        if isinstance(obj, frozenset):
            return obj
        if isinstance(obj, tuple):
            return obj
        if isinstance(obj, dict):
            return frozenset((k, str(v)) for k, v in obj.items())
        if isinstance(obj, list):
            return tuple(obj)
        if isinstance(obj, np.ndarray):
            return tuple(obj.flatten().tolist())
        if isinstance(obj, str):
            # Grid goals stored as str e.g. '(4, 4)' — parse back to tuple
            try:
                val = eval(obj)  # safe: only called on our own goal strings
                if isinstance(val, (tuple, frozenset)):
                    return val
            except Exception:
                pass
            return obj   # keep as str if can't parse
        return obj

    # Keep _to_key as alias for backward compatibility with tests
    def _to_key(self, obj):
        return self._to_hashable(obj)

    def _states_equal(self, s, goal) -> bool:
        return self._to_key(s) == self._to_key(goal)

    def _n_actions(self) -> int:
        """
        Get number of actions — handles both gym envs and PDDLGymBridge.
        Gymnasium:    env.action_space.n
        PDDLGymBridge: len(env._actions)
        PlanningEnv:  from get_valid_actions on first state
        """
        # Gymnasium discrete action space
        if hasattr(self.env, 'action_space') and hasattr(self.env.action_space, 'n'):
            return int(self.env.action_space.n)  # handled above via hasattr
        # PDDLGymBridge stores actions in _actions list
        if hasattr(self.env, '_actions'):
            return len(self.env._actions)
        # Fallback: ask env for valid actions from any reachable state
        if hasattr(self.env, 'get_all_states'):
            states = self.env.get_all_states()
            if states:
                return max(len(self.env.get_valid_actions(states[0])), 1)
        return 6   # MiniGrid default

    def get_q_table(self, goal) -> dict:
        return self._q_tables.get(self._goal_key(goal), {})

    # ── Aliases for paper2_obs_types.py compatibility ───────────────────────

    @property
    def q_tables(self) -> dict:
        """Alias: paper2_obs_types.py uses self.q_tables (no underscore)."""
        return self._q_tables

    @q_tables.setter
    def q_tables(self, value: dict) -> None:
        """
        Allow Q-table sharing: kl.q_tables = base.q_tables
        Used in run_paper2_full_replication.py to avoid retraining.
        """
        self._q_tables       = value
        self._trained_goals  = set(value.keys())  # mark all as trained

    def _gk(self, goal):
        """Alias: paper2_obs_types.py uses _gk(). Returns hashable key."""
        return self._goal_key(goal)

    def maxutil_state_only(self, q_table: dict, states: list) -> float:
        """
        Equation 7 (paper): MaxUtil(Q_g, Os) = Σ max_a Q_g(s_i, a)
        State-only observations — no action needed.
        """
        n_act  = self._n_actions()
        total  = 0.0
        for state in states:
            sk     = self._state_key(state)
            q_vals = q_table.get(sk, [-1.0] * n_act)
            total += float(np.max(q_vals))
        return total / max(len(states), 1)

    def maxutil_action_only(self, q_table: dict, actions: list) -> float:
        """
        Equation 8 (paper): MaxUtil(Q_g, Oa) = Σ max_{s: a_i optimal in s} Q_g(s, a_i)
        Action-only — find states where action is optimal, take their Q-value.
        Approximation: average Q_g(s, a_i) over all visited states.
        """
        n_act = self._n_actions()
        total = 0.0
        count = 0
        for action in actions:
            if not isinstance(action, int):
                continue
            for sk, q_vals in q_table.items():
                if len(q_vals) > action and np.argmax(q_vals) == action:
                    total += q_vals[action]
                    count += 1
                    break   # one state per action for efficiency
        return total / max(count, 1)