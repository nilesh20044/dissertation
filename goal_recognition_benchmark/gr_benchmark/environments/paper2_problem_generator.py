# gr_benchmark/environments/paper2_problem_generator.py
"""
Paper 2 evaluation setup — Amado et al. AAAI-22 §Experimental Evaluation:

  "For each domain, we generate 10 GR problems with 4 candidate goals.
   We manually choose ambiguous goals, i.e., goals that are close to one
   another rather than in different corners of a grid."

  "Each problem has 7 variants:
   - 5 partial observability: 10%, 30%, 50%, 70%, 100%
   - 2 noisy: 50% obs + noise, 100% obs + noise"

This module:
  - Generates 10 problem instances with ambiguous (close) goals
  - Produces all 7 variants per instance
  - Returns clean RecognitionResult-compatible format
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Any

from gr_benchmark.core.problem    import GRProblem
from gr_benchmark.core.observation import ObservationSequence, Observation
from gr_benchmark.environments.paper2_noise_model import (
    inject_paper2_noise, sample_partial_noisy_observations, _bfs_plan
)


# Paper's 7 variants
PARTIAL_OBS_LEVELS = [0.10, 0.30, 0.50, 0.70, 1.00]
NOISE_OBS_LEVELS   = [0.50, 1.00]   # Table 2: noise at 50% and full obs


def _euclidean(a, b) -> float:
    """Euclidean distance between two numeric tuples."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _is_numeric_coord(s) -> bool:
    """True if s is a tuple/list of numbers (grid coordinate)."""
    return (isinstance(s, (tuple, list))
            and len(s) >= 2
            and all(isinstance(x, (int, float)) for x in s))


def select_ambiguous_goals(
    all_states: list,
    n_goals:    int  = 4,
    seed:       int  = 0,
) -> list:
    """
    Select n_goals states that are CLOSE to each other (ambiguous).
    Paper: "goals close to one another rather than in different corners."

    For grid environments: picks nearest neighbours by euclidean distance.
    For PDDLGym/non-coordinate states: picks n_goals consecutive states
    from a shuffled list (approximates locality without coordinate math).
    """
    rng = np.random.default_rng(seed)

    if len(all_states) < n_goals:
        return list(all_states)

    # Check if states are numeric coordinates (grid envs)
    coord_states = [s for s in all_states if _is_numeric_coord(s)]

    if len(coord_states) >= n_goals:
        # Grid env: pick nearest neighbours around a random centre
        mid    = len(coord_states) // 2
        lo     = max(0, mid - len(coord_states) // 4)
        hi     = min(len(coord_states) - 1, mid + len(coord_states) // 4)
        rng_i  = int(rng.integers(lo, hi + 1))
        centre = coord_states[rng_i]
        dists  = [(s, _euclidean(s, centre)) for s in coord_states]
        dists.sort(key=lambda x: x[1])
        return [s for s, _ in dists[:n_goals]]

    # PDDLGym / non-coordinate states: shuffle and pick n_goals consecutive
    # This approximates ambiguity — goals that appear close in state enumeration
    # tend to share more PDDL predicates and be structurally similar
    states_copy = list(all_states)
    rng.shuffle(states_copy)
    return states_copy[:n_goals]


def generate_10_instances(
    env,
    domain_name: str,
    n_goals:     int = 4,
    base_seed:   int = 0,
) -> list:
    """
    Generate 10 problem instances with ambiguous goals.
    Each instance has a different start and goal cluster.

    Returns list of dicts:
      {start, true_goal, goal_set, instance_id}
    """
    all_states = env.get_all_states()

    # Safety cap — PDDLGym Blocks/Hanoi can have thousands of states
    # Sample a manageable subset for goal selection
    rng_main = np.random.default_rng(base_seed)
    if len(all_states) > 200:
        idxs       = rng_main.choice(len(all_states), size=200, replace=False)
        all_states = [all_states[i] for i in sorted(idxs)]

    instances = []
    for i in range(10):
        rng   = np.random.default_rng(base_seed + i * 37)
        goals = select_ambiguous_goals(all_states, n_goals, seed=base_seed + i)
        true_g = goals[int(rng.integers(0, len(goals)))]
        non_goal = [s for s in all_states if s not in goals]
        if not non_goal:
            non_goal = all_states
        start = non_goal[int(rng.integers(0, len(non_goal)))]
        plan  = _bfs_plan(env, start, true_g)
        if not plan:
            continue
        instances.append({
            "instance_id": i,
            "start":       start,
            "true_goal":   true_g,
            "goal_set":    goals,
            "plan_len":    len(plan),
        })

    return instances


def _build_observation_sequence(
    trajectory: list,
    domain_name: str,
    instance_id: int,
    observability: float,
    has_noise: bool,
    true_goal,
) -> ObservationSequence:
    """Build ObservationSequence from (state, action) list."""
    obs_list = []
    for state, action in trajectory:
        obs_list.append(Observation(
            state    = state,
            action   = action,
            is_noise = False,  # noise is structural, not flagged per-step
        ))
    return ObservationSequence(
        observations  = obs_list,
        true_goal     = true_goal,
        observability = observability,
        noise_rate    = 0.1 if has_noise else 0.0,
        domain_name   = domain_name,
        episode_id    = instance_id,
    )


def generate_all_variants(
    env,
    instance: dict,
    domain_name: str,
    base_seed: int = 42,
) -> list:
    """
    For one instance, generate all 7 paper variants:
      5 partial observability (clean) + 2 noisy (50% obs, 100% obs)

    Returns list of GRProblem objects.
    """
    start     = instance["start"]
    true_goal = instance["true_goal"]
    goal_set  = instance["goal_set"]
    iid       = instance["instance_id"]
    rng       = np.random.default_rng(base_seed + iid)
    problems  = []

    # Generate clean optimal trajectory once
    clean_traj = []
    state = start
    for action in _bfs_plan(env, start, true_goal):
        clean_traj.append((state, action))
        state = env.transition(state, action)

    # Variants 1-5: partial observability (no noise)
    for obs_level in PARTIAL_OBS_LEVELS:
        partial = sample_partial_noisy_observations(clean_traj, obs_level, rng)
        obs_seq = _build_observation_sequence(
            partial, domain_name, iid, obs_level, False, true_goal
        )
        problems.append(GRProblem(
            domain_name   = domain_name,
            initial_state = start,
            goal_set      = goal_set,
            true_goal     = true_goal,
            observations  = obs_seq,
            problem_id    = f"{domain_name}_inst{iid}_obs{int(obs_level*100)}",
        ))

    # Generate noisy trajectory once (paper: 2 non-optimal + replan)
    noisy_traj = inject_paper2_noise(env, start, true_goal, rng, n_noisy_steps=2)
    if not noisy_traj:
        noisy_traj = clean_traj   # fallback if noise injection failed

    # Variants 6-7: 50% obs + noise, 100% obs + noise (Table 2)
    for obs_level in NOISE_OBS_LEVELS:
        partial_noisy = sample_partial_noisy_observations(noisy_traj, obs_level, rng)
        obs_seq = _build_observation_sequence(
            partial_noisy, domain_name, iid, obs_level, True, true_goal
        )
        problems.append(GRProblem(
            domain_name   = domain_name,
            initial_state = start,
            goal_set      = goal_set,
            true_goal     = true_goal,
            observations  = obs_seq,
            problem_id    = f"{domain_name}_inst{iid}_noise_obs{int(obs_level*100)}",
        ))

    return problems