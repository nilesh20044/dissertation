#!/usr/bin/env python3
"""
run_paper2_full_replication.py
==============================
Paper 2 Table 1 replication — Amado et al. AAAI-22 (GRAQL).

Uses graql3.py — the archive version verified to produce Paper 2 numbers.

Corrected parameters vs earlier run_paper2_experiments.py:
  alpha      = 0.5   (paper experiments — not the class default 0.1)
  gamma      = 0.9
  n_episodes = 500   (paper Table 1 — not the class default 1000)
  reward     = 1.0   (matches tabular_q_learner.py — not 100.0)
  eps_floor  = 0.30  (constant in graql3 — not 0.01 as in old graql.py)
  max_steps  = 100   (constant in graql3 — not 50 as in old graql.py)

Domains (closest available to Paper 2 Table 1):
  BlocksWorld  -- tabular 3-block stacking  (Paper 2 used PDDLGym Blocks)
  Hanoi        -- tabular Tower of Hanoi    (Paper 2 used PDDLGym Hanoi)
  GridOpen     -- 5x5 open grid             (Paper 2 used SkGrid -- not public)

Usage:
  python run_paper2_full_replication.py
  python run_paper2_full_replication.py --quick
  python run_paper2_full_replication.py --episodes 1000 --n-problems 20
  python run_paper2_full_replication.py --domains BlocksWorld Hanoi
"""

import argparse, os, sys, time, csv, random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Paper 2 verified parameters
PAPER_ALPHA      = 0.5
PAPER_GAMMA      = 0.9
PAPER_N_EPISODES = 500
PAPER_N_GOALS    = 4
OBS_LEVELS       = [0.1, 0.3, 0.5, 0.7, 1.0]


# =============================================================================
# 1. DOMAIN LOADING
# =============================================================================

def _ensure_action_space(env):
    """
    graql3 requires env.action_space.n.
    PureGridEnv has action_name() but not action_space — patch it in.
    """
    if not hasattr(env, "action_space") or not hasattr(env.action_space, "n"):
        # Determine n_actions from a sample state
        try:
            sample = env.get_all_states()[0]
            n = len(env.get_valid_actions(sample))
        except Exception:
            n = 4   # fallback for 4-directional grids
        # Try all actions to find the true maximum
        try:
            all_actions = set()
            for s in env.get_all_states()[:20]:
                all_actions.update(env.get_valid_actions(s))
            n = max(all_actions) + 1   # actions are 0-indexed integers
        except Exception:
            pass
        from types import SimpleNamespace
        env.action_space = SimpleNamespace(n=n)
    return env


def load_domains(requested=None):
    from gr_benchmark.environments.blocks_world import BlocksWorldEnv
    from gr_benchmark.environments.hanoi       import HanoiEnv
    from gr_benchmark.environments.pure_grid   import PureGridEnv

    available = {}

    try:
        env = BlocksWorldEnv(blocks=["A","B","C"])
        available["BlocksWorld"] = _ensure_action_space(env)
        print(f"  [OK] BlocksWorld (3 blocks, tabular, "
              f"actions={available['BlocksWorld'].action_space.n})")
    except Exception as e:
        print(f"  [SKIP] BlocksWorld: {e}")

    try:
        env = HanoiEnv(n_disks=3, n_pegs=3)
        available["Hanoi"] = _ensure_action_space(env)
        print(f"  [OK] Hanoi (3 disks, 3 pegs, tabular, "
              f"actions={available['Hanoi'].action_space.n})")
    except Exception as e:
        print(f"  [SKIP] Hanoi: {e}")

    try:
        env = PureGridEnv(size=5, walls=set())
        available["GridOpen"] = _ensure_action_space(env)
        print(f"  [OK] GridOpen 5x5 (SkGrid substitute, "
              f"actions={available['GridOpen'].action_space.n})")
    except Exception as e:
        print(f"  [SKIP] GridOpen: {e}")

    if requested:
        available = {k: v for k, v in available.items() if k in requested}
    return available


# =============================================================================
# 2. GOAL + OBSERVATION GENERATION
# =============================================================================

def make_goal_sets(env, n_goals, n_problems, seed):
    rng    = random.Random(seed)
    states = list(env.get_all_states())
    n_goals = min(n_goals, len(states))
    problems, seen = [], set()
    attempts = 0
    while len(problems) < n_problems and attempts < n_problems * 50:
        attempts += 1
        chosen = tuple(rng.sample(states, n_goals))
        key    = frozenset(str(g) for g in chosen)
        if key not in seen:
            seen.add(key)
            problems.append(list(chosen))
    return problems


def make_observation(env, start, goal, obs_level, seed):
    try:
        plan = env.optimal_plan(start, goal)
    except Exception:
        return []
    if not plan:
        return []

    trajectory, state = [], start
    for action in plan:
        trajectory.append((state, action))
        try:
            state = env.transition(state, action)
        except Exception:
            break

    if not trajectory:
        return []

    rng     = random.Random(seed)
    n_obs   = max(1, round(len(trajectory) * obs_level))
    indices = sorted(rng.sample(range(len(trajectory)),
                                min(n_obs, len(trajectory))))
    return [trajectory[i] for i in indices]


# =============================================================================
# 3. RECOGNITION USING GRAQL3
# =============================================================================

def score_goals(rec, goal_set, obs_states, obs_actions, measure):
    from gr_benchmark.recognisers.graql3 import _softmin
    rec.train(goal_set)

    raw = []
    for goal in goal_set:
        if measure == "maxutil":
            d = rec._maxutil(goal, obs_states)
        elif measure == "kl":
            d = rec._kl(goal, obs_states, obs_actions)
        elif measure == "divpoint":
            d = rec._divpoint(goal, obs_states, obs_actions)
        elif measure == "draco":
            d = rec._draco(goal, obs_states)
        else:
            d = rec._maxutil(goal, obs_states)
        raw.append(d)

    probs    = _softmin(np.array(raw, dtype=float))
    best_idx = int(np.argmax(probs))
    return best_idx


# =============================================================================
# 4. RUN ONE DOMAIN
# =============================================================================

def run_domain(env, domain_name, n_episodes, n_problems, seed, measures):
    from gr_benchmark.recognisers.graql3 import GRAQLRecogniser

    print(f"\n  {'-'*52}")
    print(f"  {domain_name}")
    all_states = list(env.get_all_states())
    print(f"  States: {len(all_states)}  Actions: {env.action_space.n}")

    goal_sets = make_goal_sets(env, PAPER_N_GOALS, n_problems, seed)
    if not goal_sets:
        print(f"  [WARN] no goal sets generated"); return {}

    print(f"  Problems: {len(goal_sets)}  Goals/problem: {len(goal_sets[0])}")

    # Train Q-tables ONCE, share across all measures
    all_goals = list({str(g): g for gs in goal_sets for g in gs}.values())
    print(f"  Training: {len(all_goals)} goals x {n_episodes} episodes...", flush=True)
    t0 = time.time()

    base = GRAQLRecogniser(env, measure="maxutil",
                           alpha=PAPER_ALPHA, gamma=PAPER_GAMMA,
                           n_episodes=n_episodes)
    base.train(all_goals)
    print(f"  Training done in {time.time()-t0:.1f}s")

    # Create one recogniser per measure, sharing Q-tables
    recs = {}
    for m in measures:
        r = GRAQLRecogniser(env, measure=m, alpha=PAPER_ALPHA,
                            gamma=PAPER_GAMMA, n_episodes=n_episodes)
        r.q_tables = base.q_tables
        recs[m] = r

    # Run recognition across all problems and obs levels
    results = {m: {obs: [] for obs in OBS_LEVELS} for m in measures}
    results["Random"] = {obs: [] for obs in OBS_LEVELS}

    for pi, goal_set in enumerate(goal_sets):
        true_goal = goal_set[0]
        start     = all_states[pi % len(all_states)]

        for obs_level in OBS_LEVELS:
            obs = make_observation(env, start, true_goal, obs_level,
                                   seed=seed + pi * 100)
            if not obs:
                continue

            obs_states  = [base._state_key(s) for s, _ in obs]
            obs_actions = [a for _, a in obs]

            for m, rec in recs.items():
                best_idx = score_goals(rec, goal_set, obs_states,
                                       obs_actions, m)
                results[m][obs_level].append(goal_set[best_idx] == true_goal)

            # Random baseline
            rand_idx = random.Random(seed + pi).randint(0, len(goal_set)-1)
            results["Random"][obs_level].append(
                goal_set[rand_idx] == true_goal)

    return results


# =============================================================================
# 5. PRINT + SAVE
# =============================================================================

def acc(vals):
    return sum(vals) / len(vals) if vals else 0.0

def print_table(all_results, measures):
    rec_names = measures + ["Random"]
    print("\n")
    print("=" * 72)
    print("  PAPER 2 REPLICATION — Amado, Pereira & Meneguzzi (AAAI-22)")
    print("  graql3.py  |  alpha=0.5  gamma=0.9  eps_floor=0.3")
    print("  reward=1.0  |  max_steps=100  |  Q_init=-1.0")
    print("=" * 72)

    hdr = f"  {'Domain':<16} {'Obs':>5}  "
    hdr += "  ".join(f"{m:>9}" for m in rec_names)
    print(hdr)

    all_accs = {m: [] for m in rec_names}

    for domain, results in all_results.items():
        print("  " + "-"*68)
        for i, obs in enumerate(OBS_LEVELS):
            pfx = f"  {domain:<16}" if i == 0 else f"  {'':<16}"
            row = f"{pfx} {int(obs*100):>4}%  "
            for m in rec_names:
                vals = results.get(m, {}).get(obs, [])
                a    = acc(vals)
                row += f"  {a*100:>7.1f}%"
                all_accs[m].append(a)
            print(row)

    print("  " + "="*68)
    mean_row = f"  {'Mean':<16} {'all':>5}  "
    for m in rec_names:
        mean_row += f"  {np.mean(all_accs[m])*100:>7.1f}%"
    print(mean_row)
    print("=" * 72)


def save_csv(all_results, measures, n_episodes, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fname = os.path.join(out_dir,
        f"paper2_graql3_{n_episodes}ep_{int(time.time())}.csv")
    rows = []
    for domain, results in all_results.items():
        for m in measures + ["Random"]:
            for obs in OBS_LEVELS:
                vals = results.get(m, {}).get(obs, [])
                if vals:
                    rows.append({
                        "domain": domain, "measure": m,
                        "obs": obs, "accuracy": round(acc(vals), 3),
                        "n": len(vals)
                    })
    with open(fname, "w", newline="") as f:
        w = csv.DictWriter(f,
            fieldnames=["domain","measure","obs","accuracy","n"])
        w.writeheader(); w.writerows(rows)
    print(f"  CSV: {fname}")
    return fname


# =============================================================================
# 6. MAIN
# =============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Paper 2 GRAQL Table 1 replication using graql3.py")
    p.add_argument("--quick",      action="store_true",
                   help="200 ep, 3 problems — fast smoke test")
    p.add_argument("--episodes",   type=int, default=PAPER_N_EPISODES)
    p.add_argument("--n-problems", type=int, default=20,
                   help="Problems per domain (paper uses 10)")
    p.add_argument("--domains",    nargs="+", default=None,
                   help="BlocksWorld Hanoi GridOpen")
    p.add_argument("--measures",   nargs="+",
                   default=["maxutil","kl","divpoint"])
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--out",        default="results/paper2")
    args = p.parse_args()

    n_ep   = 200 if args.quick else args.episodes
    n_prob = 3   if args.quick else args.n_problems

    print("=" * 60)
    print("  Paper 2 GRAQL — graql3.py (archive, verified)")
    print(f"  alpha={PAPER_ALPHA}  gamma={PAPER_GAMMA}  "
          f"eps_floor=0.30  reward=1.0  max_steps=100")
    print(f"  Episodes: {n_ep}  Problems: {n_prob}  Goals: {PAPER_N_GOALS}")
    print("=" * 60)

    print("\nLoading domains...")
    domains = load_domains(args.domains)
    if not domains:
        print("No domains."); return

    all_results = {}
    t0 = time.time()
    for name, env in domains.items():
        r = run_domain(env, name, n_ep, n_prob, args.seed, args.measures)
        if r:
            all_results[name] = r

    if all_results:
        print_table(all_results, args.measures)
        save_csv(all_results, args.measures, n_ep, args.out)

    print(f"\n  Total: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()