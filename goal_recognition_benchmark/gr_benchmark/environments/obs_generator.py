# gr_benchmark/environments/obs_generator.py

import numpy as np
from typing import Any
from gr_benchmark.core.observation import Observation, ObservationSequence, ObservationType
from gr_benchmark.core.problem import GRProblem


class ObservationGenerator:
    """
    Generates observation sequences from gold-standard plans.

    Replicates the experimental methodology used across all 4 papers:
      - Observability levels: 10%, 30%, 50%, 70%, 100%
      - Noise rates:          0%, 10%, 15%

    Two sampling modes (matching Paper 1 & 2 methodology):
      - PARTIAL:  randomly drop steps from the plan
      - NOISY:    randomly drop steps AND inject spurious random actions
    """

    # Standard levels used in all papers
    OBSERVABILITY_LEVELS = [0.1, 0.3, 0.5, 0.7, 1.0]
    NOISE_RATES          = [0.0, 0.1, 0.15]

    def __init__(self, env, seed: int = 42):
        """
        Args:
            env:  A GridNavEnv (or any env with transition() and get_valid_actions())
            seed: RNG seed for reproducibility
        """
        self.env = env
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    #  Main public methods                                                 #
    # ------------------------------------------------------------------ #

    def generate(
        self,
        start:        tuple,
        true_goal:    tuple,
        goal_set:     list,
        observability: float = 1.0,
        noise_rate:   float  = 0.0,
        episode_id:   int    = 0,
    ) -> GRProblem:
        """
        Generate one complete GRProblem instance.

        Steps:
          1. Compute optimal plan from start -> true_goal (gold standard)
          2. Execute plan to get full (state, action, next_state) trajectory
          3. Sample trajectory at given observability level
          4. Optionally inject noise actions
          5. Wrap in GRProblem and return

        Args:
            start:          Starting state
            true_goal:      The actual goal being pursued (hidden from recogniser)
            goal_set:       All candidate goals the recogniser chooses from
            observability:  Fraction of steps to keep (0.1 to 1.0)
            noise_rate:     Fraction of observations to replace with random actions
            episode_id:     ID for tracking across experiments

        Returns:
            GRProblem ready to pass to any recogniser
        """
        assert 0.0 < observability <= 1.0, "Observability must be in (0, 1]"
        assert 0.0 <= noise_rate   <  1.0, "Noise rate must be in [0, 1)"
        assert true_goal in goal_set,      "true_goal must be in goal_set"

        # Step 1 & 2: get full trajectory
        full_trajectory = self._execute_plan(start, true_goal)

        if len(full_trajectory) == 0:
            # Already at goal — degenerate case
            full_trajectory = [Observation(state=start, action=None, next_state=start)]

        # Step 3: sample at observability level
        sampled = self._sample_trajectory(full_trajectory, observability)

        # Step 4: inject noise
        if noise_rate > 0.0:
            sampled = self._inject_noise(sampled, noise_rate, start)
            obs_type = ObservationType.NOISY
        elif observability < 1.0:
            obs_type = ObservationType.PARTIAL
        else:
            obs_type = ObservationType.FULL

        # Step 5: wrap in ObservationSequence and GRProblem
        obs_seq = ObservationSequence(
            observations  = sampled,
            true_goal     = true_goal,
            observability = observability,
            noise_rate    = noise_rate,
            domain_name   = self.env.__class__.__name__,
            episode_id    = episode_id,
        )

        return GRProblem(
            domain_name   = self.env.__class__.__name__,
            initial_state = start,
            goal_set      = goal_set,
            true_goal     = true_goal,
            observations  = obs_seq,
            problem_id    = episode_id,
        )

    def generate_batch(
        self,
        start:         tuple,
        true_goal:     tuple,
        goal_set:      list,
        n_episodes:    int   = 10,
        observability: float = 1.0,
        noise_rate:    float = 0.0,
    ) -> list[GRProblem]:
        """
        Generate multiple episodes with the same settings.
        Each episode gets a different random sample of the trajectory.
        Used to average results across random observation draws.
        """
        return [
            self.generate(
                start         = start,
                true_goal     = true_goal,
                goal_set      = goal_set,
                observability = observability,
                noise_rate    = noise_rate,
                episode_id    = i,
            )
            for i in range(n_episodes)
        ]

    def generate_full_grid(
        self,
        start:      tuple,
        true_goal:  tuple,
        goal_set:   list,
        n_episodes: int = 10,
    ) -> dict:
        """
        Generate problems at ALL standard observability/noise combinations.
        Returns a nested dict: result[observability][noise_rate] = [GRProblem, ...]

        This is the full experimental grid used in Papers 1 and 2.
        """
        results = {}
        for obs in self.OBSERVABILITY_LEVELS:
            results[obs] = {}
            for noise in self.NOISE_RATES:
                results[obs][noise] = self.generate_batch(
                    start         = start,
                    true_goal     = true_goal,
                    goal_set      = goal_set,
                    n_episodes    = n_episodes,
                    observability = obs,
                    noise_rate    = noise,
                )
        return results

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _execute_plan(self, start: tuple, goal: tuple) -> list[Observation]:
        """
        Run optimal plan and record full (state, action, next_state) trajectory.
        This is the gold-standard plan — never shown directly to the recogniser.

        Tier 2 environments (PlanningEnvironment) provide optimal_plan() directly.
        Tier 1 environments (GREnvironment) fall back to BFS here so that
        ObservationGenerator works with ALL tabular environments out of the box.
        """
        if hasattr(self.env, "optimal_plan"):
            plan = self.env.optimal_plan(start, goal)
        else:
            plan = self._bfs_plan(start, goal)
        if not plan:
            return []

        trajectory = []
        state = start

        for action in plan:
            next_state = self.env.transition(state, action)
            trajectory.append(Observation(
                state      = state,
                action     = action,
                next_state = next_state,
                is_noise   = False,
            ))
            state = next_state

        return trajectory

    def _sample_trajectory(
        self,
        trajectory:    list[Observation],
        observability: float,
    ) -> list[Observation]:
        """
        Randomly sample a fraction of trajectory steps.

        Methodology from Pereira et al. 2020:
          - Always keep the FIRST observation (preserves start context)
          - Randomly sample the remainder at the given rate
          - Preserve temporal ordering of kept observations
        """
        if observability >= 1.0:
            return trajectory.copy()

        n_total  = len(trajectory)
        n_keep   = max(1, int(np.ceil(n_total * observability)))

        # Always keep index 0, sample rest without replacement
        if n_total <= 1:
            return trajectory.copy()

        rest_indices = self.rng.choice(
            range(1, n_total),
            size      = min(n_keep - 1, n_total - 1),
            replace   = False,
        )
        kept_indices = sorted([0] + list(rest_indices))
        return [trajectory[i] for i in kept_indices]

    def _inject_noise(
        self,
        trajectory: list[Observation],
        noise_rate: float,
        start:      tuple,
    ) -> list[Observation]:
        """
        Inject spurious random actions into the observation sequence.

        Methodology from Pereira et al. 2020:
          - noise_rate fraction of observations are replaced with random valid actions
          - Noisy observations are marked with is_noise=True
          - Noisy actions are domain-legal (valid actions from some state)
            so they look plausible but don't fit any goal's plan

        Args:
            trajectory: Already-sampled (partial) trajectory
            noise_rate: Fraction of obs to replace with noise
            start:      Used to sample valid noise actions
        """
        if noise_rate <= 0.0 or len(trajectory) == 0:
            return trajectory

        result       = trajectory.copy()
        n_noise      = max(1, int(np.ceil(len(result) * noise_rate)))
        noise_idx    = self.rng.choice(len(result), size=min(n_noise, len(result)), replace=False)

        # Get all valid actions across all states for sampling noise
        all_states   = self.env.get_all_states()

        for idx in noise_idx:
            # Pick a random state and a random valid action from it
            noise_state  = all_states[self.rng.integers(0, len(all_states))]
            valid_actions = self.env.get_valid_actions(noise_state)
            if not valid_actions:
                continue
            noise_action = valid_actions[self.rng.integers(0, len(valid_actions))]
            noise_next   = self.env.transition(noise_state, noise_action)

            result[idx] = Observation(
                state      = noise_state,
                action     = noise_action,
                next_state = noise_next,
                is_noise   = True,
            )

        return result

    def _bfs_plan(self, start, goal) -> list:
        """
        Generic BFS planner for Tier 1 environments that don't have optimal_plan().
        Uses get_valid_actions() and transition() — available on all GREnvironment.
        Returns list of actions from start to goal, or [] if unreachable.
        """
        from collections import deque
        if start == goal or (hasattr(self.env, "is_goal") and self.env.is_goal(start, goal)):
            return []
        queue   = deque([(start, [])])
        visited = {start}
        while queue:
            state, path = queue.popleft()
            for action in self.env.get_valid_actions(state):
                nxt = self.env.transition(state, action)
                if nxt in visited:
                    continue
                new_path = path + [action]
                if nxt == goal or (hasattr(self.env, "is_goal") and self.env.is_goal(nxt, goal)):
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []  # no path found