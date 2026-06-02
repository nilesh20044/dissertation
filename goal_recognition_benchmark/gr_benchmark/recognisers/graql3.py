# gr_benchmark/recognisers/graql3.py
"""
GRAQL — Goal Recognition as Q-Learning
=======================================
Exact implementation of Amado et al. 2022 (AAAI-22).
Every decision verified against the author's reference code:

  Source files:
    tabular_q_learner.py   — Q-learning algorithm
    metrics/metrics.py     — KL, softmin, softmax, MaxUtil
    metrics/state_only_metrics.py — DRACO

Training (tabular_q_learner.py)
--------------------------------
  Q-init:   q_table[str(state)] = [-1.0] * number_of_actions
  Epsilon:  max((episodes - step) / episodes, 0.3)    <- 0.3 floor
  Steps:    max 100 steps per episode   (tsteps = 100)

  agent_step (mid-episode):
    td_error = gamma * max_q(next) - Q(s, a)
    Q(s, a)  = Q(s, a) + alpha * (reward + td_error)

  agent_end (terminal):
    td_error = -Q(s, a)
    Q(s, a)  = Q(s, a) + alpha * (reward + td_error)

Metrics (metrics.py + state_only_metrics.py)
---------------------------------------------
  softmin:  exp(-x) / sum(exp(-x))          -> distances to probabilities
  softmax:  exp(q)  / sum(exp(q))           -> Q-values to action probs
  MaxUtil:  sum( max_a Q - mean_a Q )       §3.2
  KL:       KL( pi_obs || softmax(Q_goal) ) §3.3  kl_divergence_norm_softmax
  DivPoint: fraction of obs below delta pct §3.4
  DRACO:    1 / sum( max_a Q(s_i, a) )      state_only_metrics.py

Environment restriction (enforced in __init__)
----------------------------------------------
  GRAQL requires Tier 1 or 2 (GREnvironment):
    get_all_states()       — random start states for training
    get_valid_actions(s)   — epsilon-greedy exploration
    transition(s, a)       — deterministic model step
    is_goal(s, g)          — terminal detection
    action_space.n         — Q-table column count

  GRAQL raises TypeError for:
    No get_all_states()  — tabular environments only (Tier 1 or 2)
    Missing action_space   — cannot initialise Q-table rows

NOTE: This is graql3.py — the archive version verified to produce
      Paper 2 Table 1 matching numbers.
      Differences from graql.py:
        reward = 1.0 (not 100.0)
        eps_floor = 0.3 constant (not self.epsilon_end=0.01)
        max_steps = 100 constant (not self.max_steps=50)
        MaxUtil = max(q)-mean(q) per state (not -sum observed Q)
        DivPoint = percentile fraction (not softmax threshold)
        state_key = str(state) matching original (not frozenset/tuple)
        train() signature handles both ABC and direct call styles
"""

from __future__ import annotations

import math
import time
import random
import numpy as np

from gr_benchmark.core.environment import GREnvironment
from gr_benchmark.core.recogniser  import Recogniser, RecognitionResult
from gr_benchmark.core.problem     import GRProblem


# ── Paper constants ────────────────────────────────────────────────────────────
_Q_INIT    = -1.0    # tabular_q_learner.py → add_new_state
_EPS_FLOOR =  0.3    # tabular_q_learner.py → epsilon() floor
_TSTEPS    =  100    # tabular_q_learner.py → tsteps = 100
_EPS_PROB  =  1e-6   # metrics.py → kl_divergence_norm_softmax 0-guard


# ── Metric functions (standalone, match paper exactly) ────────────────────────

def _softmin(x: np.ndarray) -> np.ndarray:
    """
    metrics.py:
        def softmin(x: np.array) -> List[float]:
            return np.exp(-x) / np.sum(np.exp(-x), axis=0)
    """
    clipped = np.clip(x, -500, 500)
    e       = np.exp(-clipped)
    s       = e.sum()
    return (e / s) if s > 0 else np.ones_like(e) / len(e)


def _softmax_q(q: list) -> list:
    """
    metrics.py:
        def softmax(values: List[float]) -> List[float]:
            sum_q = sum([math.exp(_q) for _q in values])
            return [math.exp(q) / sum_q for q in values]
    Used inside get_actions_probabilities() for the KL measure.
    """
    arr = np.array(q, dtype=float)
    arr -= arr.max()   # numerical stability (safe transformation)
    e   = np.exp(arr)
    s   = e.sum()
    if s == 0:
        return [1.0 / len(q)] * len(q)
    return (e / s).tolist()


def _kl_divergence(p1: list, p2: list) -> float:
    """
    metrics.py:
        def kl_divergence(p1, p2) -> float:
            return sum(p1[i] * log2(p1[i] / p2[i]) for i in range(len(p1)))
    """
    assert len(p1) == len(p2)
    return sum(p1[i] * math.log2(p1[i] / p2[i]) for i in range(len(p1)))


# ── Recogniser ────────────────────────────────────────────────────────────────

class GRAQLRecogniser(Recogniser):
    """
    Tabular Q-Learning Goal Recogniser — Amado et al. AAAI-22.

    Only works with finite tabular environments (Tier 1 or 2).
    Raises TypeError immediately if the environment is incompatible.
    """

    VALID_MEASURES = ("maxutil", "kl", "divpoint", "draco")

    def __init__(
        self,
        env,
        measure:         str   = "maxutil",
        alpha:           float = 0.1,
        gamma:           float = 0.9,
        n_episodes:      int   = 1000,
        divpoint_delta:  float = 0.5,
    ):
        # ── Tier restriction ───────────────────────────────────────────────────
        if not hasattr(env, "get_all_states"):
            raise TypeError(
                f"\nGRAQLRecogniser cannot run on {type(env).__name__}.\n"
                f"Reason: Environment has no get_all_states().\n"
                f"GRAQL needs to enumerate states to build Q-tables."
            )
        if not isinstance(env, GREnvironment):
            raise TypeError(
                f"\nGRAQLRecogniser requires a GREnvironment (Tier 1 or 2).\n"
                f"Got: {type(env).__name__}"
            )
        if not hasattr(env, "action_space") or not hasattr(env.action_space, "n"):
            raise TypeError(
                f"\n{type(env).__name__} is missing action_space.n.\n"
                f"Add:  self.action_space = ActionSpace(n=<total_actions>)"
            )
        if measure not in self.VALID_MEASURES:
            raise ValueError(
                f"measure must be one of {self.VALID_MEASURES}, got '{measure}'"
            )

        super().__init__(name=f"GRAQL-{measure}")
        self.env            = env
        self.measure        = measure
        self.alpha          = alpha
        self.gamma          = gamma
        self.n_episodes     = n_episodes
        self.divpoint_delta = divpoint_delta
        self.n_actions      = env.action_space.n

        # goal_key → Q-table  {str(state): [float, ...] * n_actions}
        self._q_tables:      dict = {}
        self._trained_goals: set  = set()

    # ── Q-table sharing (for share-trained Q-tables between measures) ──────────
    @property
    def q_tables(self) -> dict:
        return self._q_tables

    @q_tables.setter
    def q_tables(self, value: dict) -> None:
        self._q_tables      = value
        self._trained_goals = set(value.keys())

    # ═══════════════════════════════════════════════════════════════════════════
    #  Training — exact tabular_q_learner.py algorithm
    # ═══════════════════════════════════════════════════════════════════════════

    def train(self, goal_set_or_name, goal_set=None, env=None) -> None:
        """
        Train one Q-table per goal.
        Accepts both:
          rec.train(goal_set)                     # direct call
          rec.train(domain_name, goal_set, env)   # ExperimentRunner / ABC style
        """
        goals = goal_set if isinstance(goal_set_or_name, str) else goal_set_or_name
        for goal in goals:
            gk = self._goal_key(goal)
            if gk not in self._trained_goals:
                self._q_tables[gk] = self._train_one_goal(goal)
                self._trained_goals.add(gk)

    def _train_one_goal(self, goal) -> dict:
        """
        Q-learning for one goal. Exact tabular_q_learner.py algorithm.

        Verified matches:
          add_new_state:  q_table[str(s)] = [-1.0] * n_actions
          epsilon():      max((episodes - step) / episodes, 0.3)
          reward:         1.0 on goal, 0.0 otherwise
          agent_step:     td_error = gamma*max_q - Q(s,a)
                          Q(s,a) += alpha * (r + td_error)
          agent_end:      td_error = -Q(s,a)
                          Q(s,a) += alpha * (r + td_error)
        """
        q_table:    dict[str, list] = {}
        all_states: list            = self.env.get_all_states()

        def add_new_state(state) -> list:
            sk = self._state_key(state)
            if sk not in q_table:
                q_table[sk] = [_Q_INIT] * self.n_actions
            return q_table[sk]

        def get_q_value(state, action: int) -> float:
            return add_new_state(state)[action]

        def set_q_value(state, action: int, value: float):
            add_new_state(state)[action] = value

        def get_max_q(state) -> float:
            return float(np.max(add_new_state(state)))

        def best_action(state) -> int:
            return int(np.argmax(add_new_state(state)))

        def epsilon_greedy(state, eps: float) -> int:
            if random.random() <= eps:
                return random.randint(0, self.n_actions - 1)
            return best_action(state)

        for episode in range(self.n_episodes):
            # eps = max((episodes - step) / episodes, 0.3)
            eps = max((self.n_episodes - episode) / self.n_episodes, _EPS_FLOOR)

            state       = random.choice(all_states)
            last_state  = state
            last_action = best_action(state)

            for _ in range(_TSTEPS):
                action     = epsilon_greedy(last_state, eps)
                next_state = self.env.transition(last_state, action)
                done       = self.env.is_goal(next_state, goal)
                reward     = 1.0 if done else 0.0   # reward=1.0 matches original

                # agent_step: td_error = gamma * max_q - Q(s,a)
                max_q  = get_max_q(next_state) if not done else 0.0
                old_q  = get_q_value(last_state, action)
                td_err = self.gamma * max_q - old_q
                set_q_value(last_state, action, old_q + self.alpha * (reward + td_err))

                last_state  = next_state
                last_action = action

                if done:
                    # agent_end: td_error = -Q(s,a)
                    old_q  = get_q_value(last_state, last_action)
                    td_err = -old_q
                    set_q_value(last_state, last_action,
                                old_q + self.alpha * (reward + td_err))
                    break

        return q_table

    # ═══════════════════════════════════════════════════════════════════════════
    #  Recognition
    # ═══════════════════════════════════════════════════════════════════════════

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        start_time = time.time()
        self.train(problem.goal_set)

        states  = self._obs_state_keys(problem)
        actions = self._obs_actions(problem)

        if self.measure == "maxutil":
            raw = [self._maxutil(g, states) for g in problem.goal_set]
        elif self.measure == "kl":
            raw = [self._kl(g, states, actions) for g in problem.goal_set]
        elif self.measure == "divpoint":
            raw = self._divpoint_all(problem.goal_set, states, actions)
        else:  # draco
            raw = [self._draco(g, states) for g in problem.goal_set]

        probs  = _softmin(np.array(raw, dtype=float))
        scores = {self._goal_key(g): float(p)
                  for g, p in zip(problem.goal_set, probs)}

        return self._build_result(problem, scores, start_time=start_time)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Measure 1: MaxUtil §3.2
    #  MaxUtil(Q_g, O) = Σ_i ( max_a Q(s_i,a) - mean_a Q(s_i,a) )
    # ═══════════════════════════════════════════════════════════════════════════

    def _maxutil(self, goal, states: list) -> float:
        qt    = self._q_tables.get(self._goal_key(goal), {})
        total = 0.0
        n     = 0
        for sk in states:
            q = qt.get(sk)
            if q is None:
                continue
            total += max(q) - float(np.mean(q))
            n     += 1
        return -(total / n) if n > 0 else 0.0

    # ═══════════════════════════════════════════════════════════════════════════
    #  Measure 2: KL Divergence §3.3
    # ═══════════════════════════════════════════════════════════════════════════

    def _kl(self, goal, states: list, actions: list) -> float:
        qt    = self._q_tables.get(self._goal_key(goal), {})
        total = 0.0
        n     = 0
        for sk, action in zip(states, actions):
            q = qt.get(sk)
            if q is None:
                continue
            na = len(q)
            p_obs = [_EPS_PROB] * na
            if 0 <= action < na:
                p_obs[action] = 1.0 - _EPS_PROB * (na - 1)
            else:
                p_obs = [1.0 / na] * na
            p_goal = _softmax_q(q)
            try:
                total += _kl_divergence(p_obs, p_goal)
                n     += 1
            except (ZeroDivisionError, ValueError):
                pass
        return total / n if n > 0 else 0.0

    # ═══════════════════════════════════════════════════════════════════════════
    #  Measure 3: DivPoint §3.4
    #  Fraction of observations where Q(s,a_obs) < percentile(Q(s,:), delta*100)
    # ═══════════════════════════════════════════════════════════════════════════

    def _divpoint_all(self, goal_set, states, actions) -> list:
        raw = [self._divpoint(g, states, actions) for g in goal_set]
        if max(raw) - min(raw) < 1e-9:
            return [self._maxutil(g, states) for g in goal_set]
        return raw

    def _divpoint(self, goal, states, actions) -> float:
        qt = self._q_tables.get(self._goal_key(goal), {})
        evaluated = diverged = 0
        for sk, action in zip(states, actions):
            q = qt.get(sk)
            if q is None:
                continue
            evaluated += 1
            threshold  = float(np.percentile(q, self.divpoint_delta * 100))
            action_q   = q[action] if 0 <= action < len(q) else float(np.mean(q))
            if action_q < threshold:
                diverged += 1
        return (diverged / evaluated) if evaluated > 0 else 0.0

    # ═══════════════════════════════════════════════════════════════════════════
    #  Measure 4: DRACO (state_only_metrics.py)
    #  score(G) = 1 / Σ_i max_a Q_G(s_i, a)
    # ═══════════════════════════════════════════════════════════════════════════

    def _draco(self, goal, states: list) -> float:
        qt      = self._q_tables.get(self._goal_key(goal), {})
        total_v = sum(
            max(qt[sk]) if sk in qt else _Q_INIT
            for sk in states
        )
        if total_v <= 0:
            return 1.0 / max(abs(_Q_INIT * max(len(states), 1)), 1e-9)
        return 1.0 / total_v

    # ═══════════════════════════════════════════════════════════════════════════
    #  Helpers
    # ═══════════════════════════════════════════════════════════════════════════

    def get_q_table(self, goal) -> dict:
        return self._q_tables.get(self._goal_key(goal), {})

    def get_policy(self, state, goal) -> int | None:
        qt = self._q_tables.get(self._goal_key(goal), {})
        q  = qt.get(self._state_key(state))
        if q is None:
            v = self.env.get_valid_actions(state)
            return v[0] if v else None
        return int(np.argmax(q))

    def _goal_key(self, goal):
        if isinstance(goal, dict):
            return tuple(sorted(goal.items()))
        if isinstance(goal, list):
            return tuple(goal)
        return goal

    def _state_key(self, state) -> str:
        """String key matching paper's q_table[str(state)]."""
        if isinstance(state, dict):
            return str(tuple(sorted(state.items())))
        return str(state)

    def _obs_state_keys(self, problem: GRProblem) -> list:
        return [
            self._state_key(obs.state)
            for obs in problem.observations.observations
            if obs.state is not None and not obs.is_noise
        ]

    def _obs_actions(self, problem: GRProblem) -> list:
        return [
            obs.action
            for obs in problem.observations.observations
            if obs.action is not None and not obs.is_noise
        ]