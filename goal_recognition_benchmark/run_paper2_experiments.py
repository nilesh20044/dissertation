#!/usr/bin/env python3
# run_paper2_experiments.py
# =============================================================================
# Paper 2: GRAQL -- Amado et al. AAAI-22
#
# Domains (closest to paper Table 1):
#   Blocks  = PDDLGym PDDLEnvBlocks-v0
#   Hanoi   = PDDLGym PDDLEnvHanoi-v0
#   SkGrid  = open grid 5x5 (PDDLGym SkGrid not in public release)
#
# Uses paper2_problem_generator.py for:
#   10 ambiguous-goal instances per domain, 7 variants each
#   (5 partial obs: 10/30/50/70/100%, 2 noisy: 50%+noise, 100%+noise)
#
# Metrics are exact ports from experiments_graql.py:
#   measure_confusion(), _calc_metrics(), calculate_all_metrics()
#
# Methods:
#   MxU  = GRAQL MaxUtil       (Paper 2)
#   KL   = GRAQL KL divergence (Paper 2)
#   DP   = GRAQL DivPoint      (Paper 2)
#   RG   = Landmark-hgc        (Paper 1 method, used as comparison baseline)
#   Rand = Random              (lower bound)
# =============================================================================

import argparse, os, sys, time, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))


# =============================================================================
# 1. DOMAIN LOADING
# =============================================================================

def load_domains():
    """
    Load Paper 2 Table 1 domains via PDDLGym.
    Must import pddlgym before gym.make() to register environments.
    PDDLGymBridge wraps the PDDLGym env with our GREnvironment interface.
    """
    from gr_benchmark.environments.pddlgym_bridge import PDDLGymBridge
    from gr_benchmark.environments.grid_nav import make_open_grid
    domains = {}
    n_goals_meta = {}   # per-domain n_goals (separate from env dict)

    # --- Blocks ---
    try:
        import pddlgym
        import gym as _gym
        domains["Blocks"] = PDDLGymBridge(_gym.make("PDDLEnvBlocks-v0"))
        print("  [OK] Blocks (PDDLGym)")
    except Exception as e:
        print(f"  [SKIP] Blocks: {e}")

    # --- Hanoi ---
    # Try variants in order of state space size (larger = better for 4-goal problems)
    for name in ["PDDLEnvHanoiTest-v0",
                 "PDDLEnvHanoi_operator_actions-v0",
                 "PDDLEnvHanoi-v0"]:
        try:
            import pddlgym
            import gym as _gym
            bridge = PDDLGymBridge(_gym.make(name))
            n_states = len(bridge.get_all_states())
            domains["Hanoi"] = bridge
            n_goals_meta["Hanoi"] = 4 if n_states >= 10 else max(n_states, 2)
            print(f"  [OK] Hanoi ({name}, ~{n_states} states, "
                  f"n_goals={n_goals_meta['Hanoi']})")
            break
        except Exception:
            continue
    if "Hanoi" not in domains:
        print("  [SKIP] Hanoi: not found in PDDLGym")

    # --- SkGrid: try PDDLGym first, fall back to open grid ---
    for name in ["PDDLEnvSkGrid-v0", "PDDLEnvSkgrid-v0",
                 "PDDLEnvGrid-v0", "PDDLEnvNavigate-v0"]:
        try:
            import pddlgym
            import gym as _gym
            domains["SkGrid"] = PDDLGymBridge(_gym.make(name))
            print(f"  [OK] SkGrid ({name})")
            break
        except Exception:
            continue
    if "SkGrid" not in domains:
        domains["SkGrid"] = make_open_grid(5)
        print("  [SKIP] SkGrid: using open grid 5x5 (PDDLGym SkGrid not public)")

    return domains, n_goals_meta


# =============================================================================
# 2. METRICS -- exact ports from experiments_graql.py
# =============================================================================

def measure_confusion(result):
    """
    Exact port of experiments_graql.py measure_confusion(r_output).
    Handles ties in ranking. Returns (tp, fn, fp, tn).
    """
    prediction = result.correct
    ranking = sorted(result.goal_scores.items(),
                     key=lambda x: x[1], reverse=True)
    head = ranking[0]
    tail = ranking[1:]
    fn = int(not prediction)
    fp = 0
    tn = 0
    if prediction:
        for gv in tail:
            if gv[1] == head[1]: fp += 1
            else:                tn += 1
    else:
        fp = 1
        for gv in tail[:-1]:
            if gv[1] == head[1]: fp += 1
            else:                tn += 1
    return int(prediction), fn, fp, tn


def _calc_metrics(tp, fp, fn, tn, n_goals):
    """
    Exact port of experiments_graql.py _calc_metrics().
    accuracy = (tp + tn) / number_of_problems
    where number_of_problems = len(goal_set) = n_goals
    """
    accuracy  = (tp + tn) / max(n_goals, 1)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fscore    = (2*precision*recall/(precision+recall)) \
                if (precision+recall) > 0 else 0.0
    return accuracy, precision, recall, fscore


def calculate_all_metrics(d):
    """Exact port of experiments_graql.py calculate_all_metrics()."""
    tp=d["TP"]; fp=d["FP"]; fn=d["FN"]; tn=d["TN"]; n=d["len"]
    if n == 0:
        return 0,[],0,[],0,[],0,[]
    acc = (tp+tn)/n
    pre = tp/(tp+fp) if (tp+fp) > 0 else 0.0
    rec = tp/(tp+fn) if (tp+fn) > 0 else 0.0
    f1  = (2*pre*rec/(pre+rec)) if (pre+rec) > 0 else 0.0
    return acc,d["STD-ACC"], pre,d["STD-PRE"], rec,d["STD-REC"], f1,d["STD-F1"]


def _init_dr():
    return {"TP":0,"FP":0,"FN":0,"TN":0,"len":0,
            "STD-ACC":[],"STD-PRE":[],"STD-REC":[],"STD-F1":[]}


def _accum(d, tp, fn, fp, tn, n_goals):
    d["TP"]+=tp; d["FP"]+=fp; d["FN"]+=fn; d["TN"]+=tn; d["len"]+=n_goals
    acc,pre,rec,f1 = _calc_metrics(tp, fp, fn, tn, n_goals)
    d["STD-ACC"].append(acc); d["STD-PRE"].append(pre)
    d["STD-REC"].append(rec); d["STD-F1"].append(f1)


# =============================================================================
# 3. TRAIN RECOGNISERS
# =============================================================================

def train_recognisers(env, all_goals, n_episodes):
    """
    Paper 2 GRAQL methods: MxU, KL, DP.
    Train Q-tables ONCE on base, share with KL and DP (no retraining).
    Baselines: RG=Landmark (Paper 1), Rand=Random.
    """
    from gr_benchmark.recognisers.graql import GRAQLRecogniser
    from gr_benchmark.recognisers.graql_variants import (
        GRAQLKLRecogniser, GRAQLDivPointRecogniser)
    from gr_benchmark.recognisers.landmark import LandmarkRecogniser
    from gr_benchmark.recognisers.random_baseline import RandomRecogniser

    print(f"  Training GRAQL: {len(all_goals)} goals x {n_episodes:,} ep...")
    base = GRAQLRecogniser(env, measure="maxutil", n_episodes=n_episodes)
    base.train(all_goals)

    kl = GRAQLKLRecogniser(env, n_episodes=n_episodes)
    kl.q_tables = base.q_tables   # share Q-tables

    dp = GRAQLDivPointRecogniser(env, n_episodes=n_episodes)
    dp.q_tables = base.q_tables   # share Q-tables

    rg  = LandmarkRecogniser(env)      # Paper 1 comparison baseline
    rnd = RandomRecogniser(seed=42)    # Random lower bound

    return {"MxU": base, "KL": kl, "DP": dp, "RG": rg, "Rand": rnd}


# =============================================================================
# 4. EXPERIMENT LOOP
# =============================================================================

def run_domain(env, domain_name, recs, n_instances, base_seed):
    """
    Run all recognisers on one domain.
    Uses paper2_problem_generator for ambiguous-goal instances (paper setup).
    """
    from gr_benchmark.environments.paper2_problem_generator import (
        generate_10_instances, generate_all_variants,
        PARTIAL_OBS_LEVELS, NOISE_OBS_LEVELS)

    ALL_OBS = PARTIAL_OBS_LEVELS + NOISE_OBS_LEVELS
    accum = {r: {str(o): _init_dr() for o in ALL_OBS} for r in recs}

    instances = generate_10_instances(
        env, domain_name, n_goals=4, base_seed=base_seed)[:n_instances]

    if not instances:
        print(f"  [WARN] No valid instances for {domain_name}")
        return accum

    print(f"  {len(instances)} instances, {len(ALL_OBS)} obs levels each...")
    for inst in instances:
        n_goals  = len(inst["goal_set"])
        variants = generate_all_variants(env, inst, domain_name, base_seed=base_seed)
        for problem in variants:
            obs_key = str(problem.observations.observability)
            for rname, rec in recs.items():
                try:
                    result = rec.recognise(problem)
                    tp, fn, fp, tn = measure_confusion(result)
                    _accum(accum[rname][obs_key], tp, fn, fp, tn, n_goals)
                except Exception as e:
                    pass   # skip failed recognitions silently

    return accum


# =============================================================================
# 5. OUTPUT
# =============================================================================

def print_table(accum, domain_name, obs_levels, rec_names):
    print("\n  " + domain_name)
    print("  " + "{:>6}  ".format("OBS") +
          "  ".join("{:>14}".format(r) for r in rec_names))
    print("  " + "{:>6}  ".format("") +
          "  ".join("{:>14}".format("Acc / F1") for _ in rec_names))
    print("  " + "-"*78)
    for obs in obs_levels:
        row = "  {:>5}%  ".format(int(obs*100))
        for rname in rec_names:
            d = accum[rname].get(str(obs), {})
            if d and d["len"] > 0:
                acc,_,_,_,_,_,f1,_ = calculate_all_metrics(d)
                row += "  {:>5.3f}/{:.3f}  ".format(acc, f1)
            else:
                row += "  {:>14}".format("---/---")
        print(row)


def save_csv(all_accum, all_obs, rec_names, n_episodes):
    os.makedirs("results/paper2", exist_ok=True)
    fname = "results/paper2/paper2_GRAQL_{ep}ep_{ts}.csv".format(
        ep=n_episodes, ts=int(time.time()))
    rows = []
    for domain, accum in all_accum.items():
        for obs in all_obs:
            for r in rec_names:
                d = accum.get(r, {}).get(str(obs), {})
                if d and d["len"] > 0:
                    acc,_,pre,_,rec,_,f1,_ = calculate_all_metrics(d)
                    rows.append({"domain":domain,"obs":obs,"method":r,
                                 "accuracy":round(acc,3),"precision":round(pre,3),
                                 "recall":round(rec,3),"fscore":round(f1,3)})
    with open(fname,"w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=[
            "domain","obs","method","accuracy","precision","recall","fscore"])
        w.writeheader(); w.writerows(rows)
    print(f"\n  Saved: {fname}")


# =============================================================================
# 6. MAIN
# =============================================================================

def main():
    p = argparse.ArgumentParser(description="Paper 2 -- GRAQL Table 1 (Blocks/Hanoi/SkGrid)")
    p.add_argument("--quick",     action="store_true",
                   help="200 ep, 3 instances, first domain only")
    p.add_argument("--episodes",  type=int, default=500,
                   help="Q-learning episodes per goal (graql_aaai: 500 for PDDLGym)")
    p.add_argument("--instances", type=int, default=10,
                   help="Problem instances per domain (paper: 10)")
    p.add_argument("--domains",   nargs="+", default=None,
                   help="Domains to run: Blocks Hanoi SkGrid")
    p.add_argument("--seed",      type=int, default=0)
    args = p.parse_args()

    N_EP   = 200 if args.quick else args.episodes
    N_INST = 3   if args.quick else args.instances

    print("=" * 60)
    print("  Paper 2 -- GRAQL  |  Table 1 domains")
    print("  {} ep/goal  |  {} instances/domain".format(N_EP, N_INST))
    print("=" * 60)

    print("\n[1/3] Loading domains...")
    domains, n_goals_meta = load_domains()
    if args.domains:
        domains = {k: v for k, v in domains.items() if k in args.domains}
    if args.quick:
        domains = dict(list(domains.items())[:1])
    if not domains:
        print("No domains loaded."); return
    print(f"  Running: {list(domains.keys())}")

    from gr_benchmark.environments.paper2_problem_generator import (
        PARTIAL_OBS_LEVELS, NOISE_OBS_LEVELS, select_ambiguous_goals)
    ALL_OBS   = PARTIAL_OBS_LEVELS + NOISE_OBS_LEVELS
    REC_NAMES = ["MxU", "KL", "DP", "RG", "Rand"]
    all_accum = {}
    t0 = time.time()

    for domain_name, env in domains.items():
        print(f"\n--- {domain_name} ---")

        # Collect all candidate goals across instances for training
        all_states = env.get_all_states()
        if len(all_states) > 200:
            rng  = np.random.default_rng(args.seed)
            idxs = rng.choice(len(all_states), 200, replace=False)
            all_states = [all_states[i] for i in sorted(idxs)]

        train_goals = set()
        for i in range(N_INST):
            for g in select_ambiguous_goals(all_states, n_goals=4,
                                            seed=args.seed + i):
                train_goals.add(g)      # g is hashable — no str() needed
        goal_list = [s for s in all_states if s in train_goals]
        print(f"  Training goals: {len(goal_list)}")

        print("[2/3] Training GRAQL recognisers...")
        recs = train_recognisers(env, goal_list, N_EP)

        print("[3/3] Evaluating...")
        accum = run_domain(env, domain_name, recs, N_INST, args.seed)
        all_accum[domain_name] = accum
        print_table(accum, domain_name, PARTIAL_OBS_LEVELS, REC_NAMES)

    print(f"\n  Total time: {time.time()-t0:.1f}s")
    save_csv(all_accum, ALL_OBS, REC_NAMES, N_EP)
    print("Done.")


if __name__ == "__main__":
    main()