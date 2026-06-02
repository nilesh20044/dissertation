# create_minigrid_dataset.py
"""
Generates MiniGrid observation dataset for GRAQL Paper 2 replication.

Ports the original pipeline from GoalRecognitionAsRL-feature-AC:
  file_system.create_partial_observabilities_files()  ← exact port
  file_system.create_noisy_observabilities_files()    ← exact port
  utils.get_observation_file_name()                   ← exact port

File format: List[(state_tuple, action_int)]
  state_tuple = (agent_x, agent_y, agent_direction)
  action_int  = integer action 0..6

This matches our GRAQLRecogniser._kl_score() which expects
List[(state, action_int)] pairs — no conversion needed.

Directory structure (matches original file_system.py):
  dataset/{env_name}/observations/obs{i}/obs1.0.pkl
  dataset/{env_name}/observations/obs{i}/obs0.1.pkl
  ...

Usage:
    python create_minigrid_dataset.py
    python create_minigrid_dataset.py --problems 50 --noisy
    python create_minigrid_dataset.py --envs MiniGrid-Empty-9x9-v0
"""
from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── Observability levels (exact from original consts.py) ─────────────────────
PARTIAL_OBS = [0.1, 0.3, 0.5, 0.7]     # derived from obs1.0
NOISY_OBS   = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]

# ── Problem configs (from original consts.py) ─────────────────────────────────
PROBLEMS = {
    "MiniGrid-Empty-9x9-v0": {
        "goal_envs": [
            ("MiniGrid-DynamicGoalEmpty-9x9-7x7-v0", (7, 7)),
            ("MiniGrid-DynamicGoalEmpty-9x9-7x1-v0", (7, 1)),
            ("MiniGrid-DynamicGoalEmpty-9x9-4x7-v0", (4, 7)),
        ],
        "start": (1, 4, 0),   # agent_start_pos=(1,4) from registration
    },
    "MiniGrid-Lava-7x7-v0": {
        "goal_envs": [
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-7x7-v0", (7, 7)),
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-1x4-v0", (1, 4)),
            ("MiniGrid-LavaCrossingS9N1-DynamicGoal-7x1-v0", (7, 1)),
        ],
        "start": (1, 1, 0),
    },
}


# ── Observation file naming (exact port of utils.get_observation_file_name) ───

def get_obs_filename(percentage: float) -> str:
    """Exact port: utils.get_observation_file_name()"""
    return f"obs{percentage}.pkl"


# ── Trajectory recording ──────────────────────────────────────────────────────

def record_trajectory(env_wrapper, start: tuple, goal: tuple) -> list:
    """
    Run BFS optimal plan and record (state_tuple, action_int) pairs.
    
    Format: List[(state, action)]
      state  = (agent_x, agent_y, agent_direction) tuple
      action = int

    This is what GRAQLRecogniser._kl_score() expects — no conversion needed.
    """
    plan = env_wrapper.optimal_plan(start, goal)
    if not plan:
        return []

    trajectory = []
    state = start

    for action in plan:
        trajectory.append((state, action))
        state = env_wrapper.transition(state, action)
        if env_wrapper.is_goal(state, goal):
            break

    return trajectory


# ── Partial observabilities (exact port of file_system.py) ───────────────────

def create_partial_observabilities(trajectory: list, obs_dir: str,
                                    observabilities: list,
                                    rng: random.Random) -> None:
    """
    Exact port of file_system.create_partial_observabilities_files():
      n_keep = max(int(obs_pct * len(trajectory)), 1)
      sampled = random.sample(trajectory, n_keep)
      save as obs{pct}.pkl
    """
    for obs_pct in observabilities:
        n_keep  = max(int(obs_pct * len(trajectory)), 1)
        sampled = rng.sample(trajectory, n_keep)
        fpath   = os.path.join(obs_dir, get_obs_filename(obs_pct))
        with open(fpath, "wb") as f:
            pickle.dump(sampled, f)


def create_noisy_observabilities(trajectory: list, obs_dir: str,
                                  observabilities: list,
                                  rng: random.Random,
                                  all_actions: list) -> None:
    """
    Port of file_system.create_noisy_observabilities_files():
      for each (obs, action) in trajectory:
          if random() < obs_pct - 1.0: inject random action
      save as obs{pct}.pkl
    """
    for obs_pct in observabilities:
        noise_rate = obs_pct - 1.0
        noisy = []
        for state, action in trajectory:
            if rng.random() < noise_rate:
                noisy.append((state, rng.choice(all_actions)))
            else:
                noisy.append((state, action))
        fpath = os.path.join(obs_dir, get_obs_filename(obs_pct))
        with open(fpath, "wb") as f:
            pickle.dump(noisy, f)


# ── Dataset generator ─────────────────────────────────────────────────────────

def generate_dataset(env_name: str, config: dict, n_problems: int,
                     dataset_dir: str, seed: int, noisy: bool) -> None:
    """Generate full pkl dataset for one MiniGrid env."""
    from gr_benchmark.environments.minigrid_env import (
        MiniGridGRAQLWrapper, _register_custom_envs)
    _register_custom_envs()

    rng       = random.Random(seed)
    goal_envs = config["goal_envs"]
    start     = config["start"]
    true_goal = goal_envs[0][1]   # real_goal = 0 (first goal)
    all_goals = [g[1] for g in goal_envs]

    # Directory structure: dataset/{env_name}/observations/obs{i}/
    obs_root = os.path.join(dataset_dir, env_name, "observations")
    os.makedirs(obs_root, exist_ok=True)

    # Create env wrapper (use first goal's env for grid layout)
    try:
        env = MiniGridGRAQLWrapper(goal_envs[0][0], goal_pos=true_goal)
    except Exception as e:
        print(f"  ❌ Cannot create env {goal_envs[0][0]}: {e}")
        return

    all_actions = list(range(env.action_space.n))

    print(f"  Env:        {env_name}")
    print(f"  True goal:  {true_goal}  |  All goals: {all_goals}")
    print(f"  Start:      {start}")
    print(f"  Problems:   {n_problems}")

    for i in range(1, n_problems + 1):
        obs_dir = os.path.join(obs_root, f"obs{i}")
        os.makedirs(obs_dir, exist_ok=True)

        # Full trajectory (100% obs)
        trajectory = record_trajectory(env, start, true_goal)

        if not trajectory:
            print(f"    [warn] Problem {i}: empty trajectory — skipping")
            continue

        # Save full trajectory: obs1.0.pkl
        full_path = os.path.join(obs_dir, get_obs_filename(1.0))
        with open(full_path, "wb") as f:
            pickle.dump(trajectory, f)

        # Partial obs: obs0.1.pkl ... obs0.7.pkl
        create_partial_observabilities(trajectory, obs_dir, PARTIAL_OBS, rng)

        # Noisy obs: obs1.1.pkl ... obs1.8.pkl
        if noisy:
            create_noisy_observabilities(
                trajectory, obs_dir, NOISY_OBS, rng, all_actions)

        # Save goal list and real_goal (matches original dataset/)
        with open(os.path.join(obs_dir, "real_goal.pkl"), "wb") as f:
            pickle.dump(true_goal, f)
        with open(os.path.join(obs_dir, "goal_set.pkl"), "wb") as f:
            pickle.dump(all_goals, f)

        n_files = len(PARTIAL_OBS) + 1 + (len(NOISY_OBS) if noisy else 0)
        print(f"    ✅ obs{i}: {len(trajectory)} steps  →  {n_files} pkl files")

    env.close()
    print(f"\n  Saved to: {obs_root}/obs{{1..{n_problems}}}/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Generate MiniGrid pkl dataset for GRAQL Paper 2")
    p.add_argument("--problems", type=int, default=10)
    p.add_argument("--dataset",  default="dataset")
    p.add_argument("--envs",     nargs="+", default=list(PROBLEMS.keys()))
    p.add_argument("--noisy",    action="store_true")
    p.add_argument("--seed",     type=int, default=42)
    args = p.parse_args()

    print(f"\nMiniGrid Dataset Generator")
    print(f"Problems/env: {args.problems} | Noisy: {args.noisy} | Seed: {args.seed}\n")

    for env_name in args.envs:
        if env_name not in PROBLEMS:
            print(f"[skip] Unknown: {env_name}. Available: {list(PROBLEMS)}")
            continue
        print(f"{'─'*52}\n  {env_name}\n{'─'*52}")
        try:
            generate_dataset(
                env_name=env_name, config=PROBLEMS[env_name],
                n_problems=args.problems, dataset_dir=args.dataset,
                seed=args.seed, noisy=args.noisy,
            )
        except ImportError as e:
            print(f"  ❌ {e}")
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback; traceback.print_exc()

    print("\nDataset complete. Run:")
    print("  python run_paper2_experiments.py --minigrid")


if __name__ == "__main__":
    main()