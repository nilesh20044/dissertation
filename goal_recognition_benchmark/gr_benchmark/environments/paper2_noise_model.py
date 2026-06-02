# gr_benchmark/environments/paper2_noise_model.py
"""
Exact noise model from Amado et al. AAAI-22, §"Testing under Noise":

  "We add noise by first generating an optimal plan. We then randomly
   choose a step-index and inject two consecutive non-optimal actions.
   Finally, to get back to the goal we rerun the planner. Using this
   process we have four additional noisy actions per trajectory:
   two that make the agent drift away from its goal, and two to backtrack."

Result: trajectory = [optimal_steps_0..k] + [noisy_a1, noisy_a2]
                     + [replanned_step_1, replanned_step_2, ...]
Total extra actions added: 2 non-optimal + len(replan). Paper calls this
"4 noisy actions" because replanning from 2 steps away typically costs ~2.
"""

import numpy as np
from collections import deque


def _bfs_plan(env, start, goal):
    """BFS shortest path from start to goal. Returns action list."""
    if start == goal:
        return []
    frontier = deque([(start, [])])
    visited  = {start}
    while frontier:
        state, path = frontier.popleft()
        for action in env.get_valid_actions(state):
            ns = env.transition(state, action)
            if ns in visited:
                continue
            new_path = path + [action]
            if ns == goal:
                return new_path
            visited.add(ns)
            frontier.append((ns, new_path))
    return []   # no path found


def inject_paper2_noise(
    env,
    start,
    goal,
    rng: np.random.Generator,
    n_noisy_steps: int = 2,
) -> list:
    """
    Build a noisy trajectory following the paper's noise model.

    Returns list of (state, action) pairs — a full noisy trajectory.
    The trajectory has the structure:
      [clean prefix] + [n_noisy_steps non-optimal actions] + [replan to goal]

    Args:
        env:           environment with get_valid_actions() and transition()
        start:         initial state
        goal:          target goal state
        rng:           numpy random generator (for reproducibility)
        n_noisy_steps: paper uses 2

    Returns:
        list of (state, action) pairs, or empty list if BFS fails
    """
    # Step 1: generate optimal plan
    optimal_plan = _bfs_plan(env, start, goal)
    if len(optimal_plan) < n_noisy_steps + 1:
        # Plan too short to inject noise meaningfully — return clean
        state = start
        traj  = []
        for action in optimal_plan:
            traj.append((state, action))
            state = env.transition(state, action)
        return traj

    # Step 2: pick random injection point in [1, len-n_noisy_steps]
    max_k = max(1, len(optimal_plan) - n_noisy_steps)
    k     = int(rng.integers(1, max_k + 1))

    # Step 3: execute clean prefix up to step k
    traj  = []
    state = start
    for action in optimal_plan[:k]:
        traj.append((state, action))
        state = env.transition(state, action)

    # Step 4: inject n_noisy_steps non-optimal (random non-goal) actions
    for _ in range(n_noisy_steps):
        valid   = env.get_valid_actions(state)
        # Prefer actions that do NOT lead toward the goal
        optimal_from_here = _bfs_plan(env, state, goal)
        optimal_action    = optimal_from_here[0] if optimal_from_here else None
        non_optimal       = [a for a in valid if a != optimal_action]
        if not non_optimal:
            non_optimal = valid   # fallback
        noisy_action = non_optimal[int(rng.integers(0, len(non_optimal)))]
        traj.append((state, noisy_action))
        state = env.transition(state, noisy_action)
        if state == goal:
            return traj   # accidentally reached goal

    # Step 5: replan from detour state back to goal
    replan = _bfs_plan(env, state, goal)
    for action in replan:
        traj.append((state, action))
        state = env.transition(state, action)
        if state == goal:
            break

    return traj


def sample_partial_noisy_observations(
    trajectory: list,
    observability: float,
    rng: np.random.Generator,
) -> list:
    """
    Apply partial observability to a noisy trajectory.
    Randomly removes 1-observability fraction of steps.

    Paper: "We use the same trajectories in all experiments,
    removing steps randomly to achieve a specific observability ratio."
    """
    if observability >= 1.0:
        return trajectory
    n_keep = max(1, int(len(trajectory) * observability))
    idxs   = sorted(rng.choice(len(trajectory), size=n_keep, replace=False))
    return [trajectory[i] for i in idxs]