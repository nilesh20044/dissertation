# gr_benchmark/environments/planning_env_adapter.py
"""
PlanningEnvironment → GRAQL Adapter
=====================================
Wraps any PlanningEnvironment (Tier 2) so it can be passed directly
to GRAQLRecogniser, which needs env.reset() to start training episodes.

Why this exists
---------------
GRAQLRecogniser.train() calls env.reset() to get a starting state for
each Q-learning episode. PlanningEnvironment has no reset() because it
is a pure planning interface — it doesn't simulate episode starts.

This adapter adds reset() (returns a random reachable state) and
forwards everything else directly to the wrapped environment.

Usage
-----
    from gr_benchmark.environments import make_hanoi, make_hanoi_goals
    from gr_benchmark.environments.planning_env_adapter import PlanningEnvGRAQLAdapter
    from gr_benchmark.recognisers import GRAQLRecogniser, LandmarkRecogniser

    env      = make_hanoi()
    adapter  = PlanningEnvGRAQLAdapter(env, seed=42)

    # GRAQL uses the adapter (needs reset())
    graql = GRAQLRecogniser(adapter, measure="kl", n_episodes=5000)
    graql.train(goal_set)

    # Landmark uses the env directly (no reset() needed)
    landmark = LandmarkRecogniser(env, mode="huniq")

    # Both recognise the same GRProblem
    result_graql    = graql.recognise(problem)
    result_landmark = landmark.recognise(problem)

Compatibility
-------------
Passes through every method/attribute the wrapped env has, so:
- LandmarkRecogniser.train() calling env.get_all_states() works
- ObservationGenerator calling env.optimal_plan() works
- capabilities registry checking env.TIER works
"""

from __future__ import annotations

import numpy as np

from gr_benchmark.core.environment import PlanningEnvironment


class PlanningEnvGRAQLAdapter:
    """
    Minimal adapter that adds reset() to any PlanningEnvironment.

    All other calls — get_valid_actions, transition, get_all_states,
    optimal_plan, get_landmarks, action_space, TIER — are forwarded
    transparently to the wrapped environment via __getattr__.

    Parameters
    ----------
    env  : PlanningEnvironment to wrap
    seed : RNG seed for reproducible episode starts (default: None)
    """

    def __init__(self, env: PlanningEnvironment, seed: int = None):
        if not isinstance(env, PlanningEnvironment):
            raise TypeError(
                f"PlanningEnvGRAQLAdapter requires a PlanningEnvironment.\n"
                f"Got: {type(env).__name__}\n"
                f"Tier 1 environments (FrozenLake, Taxi) do not need this adapter — "
                f"they already work with GRAQLRecogniser directly."
            )
        # Store under a mangled name so __getattr__ doesn't intercept it
        self.__env  = env
        self.__rng  = np.random.default_rng(seed)
        self.__states_cache: list | None = None

    # ─── The one method PlanningEnvironment doesn't have ──────────────

    def reset(self):
        """
        Return a random reachable state as the episode start.

        GRAQLRecogniser.train() calls reset() once per episode to get
        a random starting position. For planning environments there is
        no canonical 'start' — every reachable state is valid.

        Returns a plain state (not a tuple) so GRAQL's
        `reset_result[0] if isinstance(reset_result, tuple)` guard
        still works correctly either way.
        """
        if self.__states_cache is None:
            self.__states_cache = self.__env.get_all_states()
        idx = self.__rng.integers(len(self.__states_cache))
        return self.__states_cache[idx]

    # ─── Transparent forwarding ────────────────────────────────────────

    def __getattr__(self, name: str):
        """
        Forward any attribute not defined here to the wrapped env.
        This handles: action_space, TIER, get_all_states, get_valid_actions,
        transition, is_goal, optimal_plan, get_landmarks, action_name, etc.
        """
        return getattr(self.__env, name)

    def __repr__(self) -> str:
        return f"PlanningEnvGRAQLAdapter({self.__env!r})"