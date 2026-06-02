# gr_benchmark/recognisers/paper2_obs_types.py
"""
State-only and action-only recognition (Figure 4, Amado et al. AAAI-22).

Paper: "Our next set of experiments shows the performance of GRAQL when
given state-only or action-only observations."

This wraps GRAQLRecogniser to route observations through
Equation 7 (state-only) or Equation 8 (action-only).
"""

import time
import numpy as np
from gr_benchmark.recognisers.graql import GRAQLRecogniser
from gr_benchmark.core.recogniser   import RecognitionResult
from gr_benchmark.core.problem      import GRProblem


class GRAQLStateOnlyRecogniser(GRAQLRecogniser):
    """
    MaxUtil with state-only observations (Equation 7).
    MaxUtil(Q_g, Os) = Σ max_a Q_g(s_i, a)

    Paper: all versions of MaxUtil perform well in Blocks and Hanoi.
    """

    def __init__(self, env, **kwargs):
        kwargs.setdefault("measure", "maxutil")
        super().__init__(env, **kwargs)
        self.name = "GRAQL-StateOnly"

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        untrained = [g for g in problem.goal_set
                     if self._gk(g) not in self.q_tables]
        if untrained:
            self.train(untrained)

        t0     = time.time()
        # Extract STATES only (no actions)
        states = [o.state for o in problem.observations.observations
                  if not o.is_noise and o.state is not None]

        raw = {}
        for goal in problem.goal_set:
            gk      = self._gk(goal)
            q       = self.q_tables.get(gk, {})
            raw[gk] = self.maxutil_state_only(q, states)   # Equation 7

        runtime_ms     = (time.time() - t0) * 1000
        predicted_gk   = max(raw, key=raw.get)
        predicted_goal = next(g for g in problem.goal_set
                              if self._gk(g) == predicted_gk)

        vals  = np.array(list(raw.values()), dtype=float)
        vals -= vals.max()
        exp_v = np.exp(vals)
        probs = {gk: float(p) for gk, p in zip(raw.keys(), exp_v / exp_v.sum())}

        return RecognitionResult(
            problem_id     = problem.problem_id,
            recogniser     = self.name,
            domain         = problem.domain_name,
            true_goal      = self._gk(problem.true_goal),
            predicted_goal = predicted_gk,
            goal_scores    = probs,
            correct        = (predicted_goal == problem.true_goal),
            runtime_ms     = runtime_ms,
            observability  = problem.observability(),
            noise_rate     = problem.noise_rate(),
        )


class GRAQLActionOnlyRecogniser(GRAQLRecogniser):
    """
    MaxUtil with action-only observations (Equation 8).
    MaxUtil(Q_g, Oa) = Σ max_{s in Opt(a_i|Q_g)} Q_g(s, a_i)

    Paper note: underperforms on SkGrid because every action is optimal
    for ~half of states in grid navigation (many equal-length paths).
    """

    def __init__(self, env, **kwargs):
        kwargs.setdefault("measure", "maxutil")
        super().__init__(env, **kwargs)
        self.name = "GRAQL-ActionOnly"

    def recognise(self, problem: GRProblem) -> RecognitionResult:
        untrained = [g for g in problem.goal_set
                     if self._gk(g) not in self.q_tables]
        if untrained:
            self.train(untrained)

        t0      = time.time()
        # Extract ACTIONS only (no states)
        actions = [o.action for o in problem.observations.observations
                   if not o.is_noise and o.action is not None]

        raw = {}
        for goal in problem.goal_set:
            gk      = self._gk(goal)
            q       = self.q_tables.get(gk, {})
            raw[gk] = self.maxutil_action_only(q, actions)  # Equation 8

        runtime_ms     = (time.time() - t0) * 1000
        predicted_gk   = max(raw, key=raw.get)
        predicted_goal = next(g for g in problem.goal_set
                              if self._gk(g) == predicted_gk)

        vals  = np.array(list(raw.values()), dtype=float)
        vals -= vals.max()
        exp_v = np.exp(vals)
        probs = {gk: float(p) for gk, p in zip(raw.keys(), exp_v / exp_v.sum())}

        return RecognitionResult(
            problem_id     = problem.problem_id,
            recogniser     = self.name,
            domain         = problem.domain_name,
            true_goal      = self._gk(problem.true_goal),
            predicted_goal = predicted_gk,
            goal_scores    = probs,
            correct        = (predicted_goal == problem.true_goal),
            runtime_ms     = runtime_ms,
            observability  = problem.observability(),
            noise_rate     = problem.noise_rate(),
        )