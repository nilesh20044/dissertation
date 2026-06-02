# run_paper1_experiments.py
"""
Paper 1 Replication — Pereira, Oren & Meneguzzi (2020)
"Landmark-Based Approaches for Goal Recognition as Planning"
AIJ 279, 103217.

Tracks ALL metrics from original run_goalrecognizer.py:
  CORRECT, SPREAD (S in G), OBSERVATIONS, HYPS, TIME
  
Supports θ sweep (0, 0.1, 0.2) to replicate Table 2 and Table A.3.

Usage:
    python run_paper1_experiments.py --quick
    python run_paper1_experiments.py --episodes 50
    python run_paper1_experiments.py --use-jar --pddl-dataset ..\goal-plan-recognition-dataset
    python run_paper1_experiments.py --use-jar --pddl-dataset ..\goal-plan-recognition-dataset --theta-sweep
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gr_benchmark.environments       import ObservationGenerator
from gr_benchmark.environments       import make_open_grid, make_maze_grid
from gr_benchmark.environments       import make_3block_world, make_standard_goals_3block
from gr_benchmark.environments.hanoi      import make_hanoi
from gr_benchmark.environments.four_rooms import make_four_rooms, make_four_rooms_goals
from gr_benchmark.recognisers.landmark    import LandmarkRecogniser
from gr_benchmark.recognisers.landmark_jar import JARLandmarkRecogniser, run_jar_domain
from gr_benchmark.recognisers.graql        import GRAQLRecogniser
from gr_benchmark.core.observation        import Observation, ObservationSequence
from gr_benchmark.core.problem            import GRProblem

OBS_LEVELS = [0.10, 0.30, 0.50, 0.70, 1.00]
MODES      = ["hgc", "huniq", "filter"]
GRAQL_MEASURES = ["maxutil", "kl"]

ALL_PDDL_DOMAINS = [
    "blocks-world", "ferry", "depots", "driverlog", "dwr",
    "easy-ipc-grid", "logistics", "miconic", "rovers",
    "satellite", "sokoban", "zeno-travel", "campus",
    "intrusion-detection", "kitchen",
]


# ── Tabular domain setup ───────────────────────────────────────────

def get_tabular_domain(name):
    if name == "GridOpen":
        env = make_open_grid(5)
        return env, (0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)]
    if name == "GridMaze":
        env   = make_maze_grid()
        start = (0,0)
        goals = [g for g in [(4,4),(0,4),(4,0),(2,2)] if env.optimal_plan(start,g)]
        return env, start, goals[0], goals
    if name == "BlocksWorld":
        env = make_3block_world()
        s,g,gs = make_standard_goals_3block()
        return env, s, g, gs
    if name == "Hanoi":
        env = make_hanoi(n_disks=3, n_pegs=3)
        return env, (0,0,0), (2,2,2), [(1,1,1),(2,2,2)]
    if name == "FourRooms":
        env = make_four_rooms(11)
        s,g,gs = make_four_rooms_goals(env)
        return env, s, g, gs
    raise ValueError(name)


# ── Tabular experiment ─────────────────────────────────────────────

def run_python_landmark_pddl(domain_name, domain_dir, max_per_obs=20,
                              threshold=0.0, modes=None, extractor="RPG"):
    """
    Run Python Landmark (RPG or BFS) on Pereira PDDL dataset.
    Uses pddl_parser + pddl_environment — no JAR needed.
    Produces same format as run_jar_domain for direct comparison.
    extractor="RPG" uses our Python backward-chaining implementation.
    extractor="BFS" uses path intersection on PDDL state space.
    """
    from gr_benchmark.environments.pddl_environment import load_pddl_problem
    from gr_benchmark.recognisers.landmark import LandmarkRecogniser
    from gr_benchmark.gr_interface import ObsAdapter
    from collections import defaultdict
    from pathlib import Path
    import time

    modes = modes or MODES
    OBS_DIRS = {"10":0.10,"30":0.30,"50":0.50,"70":0.70,"100":1.00}

    by_obs = {}
    for d, pct in OBS_DIRS.items():
        subdir = Path(domain_dir) / d
        if subdir.exists():
            tars = sorted(subdir.glob("*.tar.bz2"))[:max_per_obs]
            if tars:
                by_obs[pct] = tars

    if not by_obs:
        print(f"  [skip] no tar files: {domain_dir}")
        return {}

    n_files = sum(len(v) for v in by_obs.values())
    print(f"\n{'─'*55}")
    print(f"  {domain_name}  (Python Landmark — {extractor})")
    print(f"{'─'*55}")
    print(f"  {n_files} files across obs levels {sorted(by_obs)}")

    out = {}
    for mode in modes:
        data = defaultdict(lambda: {"correct":0,"total":0,"spread":0.0,"rt":0.0})
        t0 = time.time()
        for obs_pct, tars in sorted(by_obs.items()):
            for tar in tars:
                try:
                    env, init, true_goal, goal_set, obs_actions, _ = \
                        load_pddl_problem(str(tar))
                    # Pass extractor so RPG actually runs on the PDDL env
                    rec = LandmarkRecogniser(env, mode=mode,
                                             threshold=threshold,
                                             extractor=extractor)
                    adapter = ObsAdapter(env)
                    problem = adapter.from_pddl_data(
                        init, true_goal, goal_set, obs_actions, obs_pct)
                    result = rec.recognise(problem)
                    data[obs_pct]["correct"] += int(result.correct)
                    data[obs_pct]["total"]   += 1
                    data[obs_pct]["rt"]      += result.runtime_ms
                except Exception:
                    data[obs_pct]["total"] = data[obs_pct].get("total", 0) + 1

        elapsed = time.time() - t0
        _print_row(mode, data, elapsed, prefix=f"PY-{extractor}-")
        out[mode] = data

    return out


def run_tabular(name, n_episodes, seed, threshold=0.0):
    print(f"\n{'─'*55}\n  {name}\n{'─'*55}")
    try:
        env, start, true_goal, goals = get_tabular_domain(name)
    except Exception as e:
        print(f"  [skip] {e}"); return {}

    gen = ObservationGenerator(env, seed=seed)
    out = {}

    for mode in MODES:
        rec  = LandmarkRecogniser(env, mode=mode, threshold=threshold)
        data = defaultdict(lambda: {
            "correct":0, "total":0, "spread":0.0, "rt":0.0, "n_obs":0})
        t0 = time.time()

        for obs in OBS_LEVELS:
            for ep in range(n_episodes):
                try:
                    prob   = gen.generate(start, true_goal, goals,
                                          observability=obs, noise_rate=0.0,
                                          episode_id=ep)
                    result = rec.recognise(prob)
                    d = data[obs]
                    d["correct"] += int(result.correct)
                    d["spread"]  += result.spread()
                    d["rt"]      += result.runtime_ms
                    d["n_obs"]   += len(prob.observations)
                    d["total"]   += 1
                except Exception:
                    data[obs]["total"] += 1

        elapsed = time.time() - t0
        _print_row(mode, data, elapsed)
        out[mode] = data

    # ── GRAQL comparison ──────────────────────────────────────────
    for measure in GRAQL_MEASURES:
        try:
            # Paper 2 exact parameters (from graql_aaai source):
            # alpha=0.5, gamma=0.9, 500 episodes, epsilon: 1.0 -> 0.30
            graql_n_ep = max(500, n_episodes * 10)
            rec = GRAQLRecogniser(env, measure=measure, n_episodes=graql_n_ep,
                                  alpha=0.5, gamma=0.9, epsilon_end=0.30)
            rec.train(goals)
            data = defaultdict(lambda: {
                "correct":0, "total":0, "spread":0.0, "rt":0.0, "n_obs":0})
            t0 = time.time()

            for obs in OBS_LEVELS:
                for ep in range(n_episodes):
                    try:
                        prob   = gen.generate(start, true_goal, goals,
                                              observability=obs, noise_rate=0.0,
                                              episode_id=ep)
                        result = rec.recognise(prob)
                        d = data[obs]
                        d["correct"] += int(result.correct)
                        d["spread"]  += 1  # GRAQL always picks 1 goal
                        d["rt"]      += result.runtime_ms
                        d["n_obs"]   += len(prob.observations)
                        d["total"]   += 1
                    except Exception:
                        data[obs]["total"] += 1

            elapsed = time.time() - t0
            _print_row(f"GRAQL-{measure}", data, elapsed)
            out[f"GRAQL-{measure}"] = data
        except Exception as e:
            print(f"  [GRAQL-{measure} skip] {e}")

    return out


# ── JAR PDDL experiment ────────────────────────────────────────────

def _print_row(mode, data, elapsed, prefix="Landmark-"):
    accs = []
    spreads = []
    tc = tt = 0
    for obs in OBS_LEVELS:
        d = data.get(obs, {"correct":0,"total":0,"spread":0.0})
        n = d["total"]
        a = d["correct"]/n if n else None
        s = d["spread"]/n  if n else None
        accs.append(f"{a:.2f}" if a is not None else " — ")
        spreads.append(f"{s:.1f}" if s is not None else "—")
        tc += d["correct"]; tt += n

    avg  = f"{tc/tt:.2f}" if tt else " — "
    row  = f"  {prefix}{mode:<6} " + "  ".join(accs) + f"   avg={avg}  ({elapsed:.1f}s)"
    spread_row = f"  {'':>{len(prefix)+6}} S=" + "   ".join(spreads)
    print(row)
    print(spread_row)


def print_full_table(all_results):
    """Print Table 2 / Table A.3 style output with Acc AND Spread."""
    print(f"\n{'='*75}")
    print(f"  PAPER 1 REPLICATION — Pereira, Oren & Meneguzzi (2020)")
    print(f"  Metrics: Acc = accuracy, S = avg spread (# recognized goals)")
    print(f"{'='*75}")
    hdr = "  {:22} {:8} ".format("Domain","Mode")
    hdr += "  ".join(f"{int(o*100):>4}%" for o in OBS_LEVELS)
    hdr += "    Avg     AvgS  AvgT(ms)"
    print(hdr)
    print(f"{'─'*75}")

    for domain, res in sorted(all_results.items()):
        for mode in MODES:
            if mode not in res: continue
            d = res[mode]
            accs, spreads = [], []
            tc=tt=ts=tr=0
            for obs in OBS_LEVELS:
                b = d.get(obs, {"correct":0,"total":0,"spread":0.0,"rt":0.0})
                n = b["total"]
                a = b["correct"]/n if n else None
                s = b["spread"]/n  if n else None
                accs.append(f"{a:.2f}" if a is not None else "  —")
                spreads.append(f"{s:.1f}" if s is not None else "—")
                tc += b["correct"]; tt += n
                ts += b.get("spread",0); tr += b.get("rt",0)

            avg_acc  = f"{tc/tt:.2f}" if tt else "—"
            avg_spr  = f"{ts/tt:.1f}" if tt else "—"
            avg_rt   = f"{tr/tt:.0f}" if tt else "—"
            print(f"  {domain:<22} {mode:<8} " +
                  "  ".join(f"{v:>5}" for v in accs) +
                  f"  {avg_acc:>5}  {avg_spr:>5}  {avg_rt:>6}")
        print()


def save_results(out_dir: Path, all_results: dict, theta: float):
    """Save CSV and JSON matching original run_goalrecognizer.py format."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV: one row per (domain, mode, obs_level)
    rows = []
    for domain, res in all_results.items():
        for mode in MODES:
            if mode not in res: continue
            for obs in OBS_LEVELS:
                d = res[mode].get(obs, {})
                n = d.get("total", 0)
                rows.append({
                    "domain":       domain,
                    "mode":         mode,
                    "theta":        theta,
                    "obs_pct":      f"{int(obs*100)}%",
                    "n_problems":   n,
                    "accuracy":     f"{d.get('correct',0)/n:.4f}" if n else "",
                    "spread":       f"{d.get('spread',0)/n:.4f}"  if n else "",
                    "avg_obs":      f"{d.get('n_obs',0)/n:.1f}"   if n else "",
                    "avg_rt_ms":    f"{d.get('rt',0)/n:.1f}"      if n else "",
                })

    fpath = out_dir / f"results_theta{int(theta*100):02d}.csv"
    with open(fpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader(); w.writerows(rows)

    # JSON: full data
    jpath = out_dir / f"results_theta{int(theta*100):02d}.json"
    jpath.write_text(json.dumps({
        "theta": theta,
        "results": {
            domain: {
                mode: {
                    str(obs): {
                        "correct":   d.get("correct",0),
                        "total":     d.get("total",0),
                        "spread":    round(d.get("spread",0)/max(d.get("total",1),1), 3),
                        "avg_rt_ms": round(d.get("rt",0)/max(d.get("total",1),1), 1),
                        "avg_obs":   round(d.get("n_obs",0)/max(d.get("total",1),1), 1),
                    }
                    for obs, d in res[mode].items()
                }
                for mode in MODES if mode in res
            }
            for domain, res in all_results.items()
        }
    }, indent=2))

    print(f"\n  Saved: {fpath.name}  {jpath.name}")


# ── Main ───────────────────────────────────────────────────────────

TABULAR_DOMAINS = ["GridOpen","GridMaze","BlocksWorld","Hanoi","FourRooms"]


def run_one_theta(args, theta):
    """Run all experiments for one theta value."""
    out_dir = Path(args.out)
    t_start = time.time()
    all_results = {}

    print(f"\n{'='*55}")
    print(f"  θ = {theta}  |  episodes={args.episodes}")
    print(f"{'='*55}")

    # Tabular — only runs when --use-jar is NOT set
    # (JAR and Python Landmark are separate evaluation paths)
    if not args.use_jar:
        for name in args.tabular:
            res = run_tabular(name, args.episodes, args.seed, threshold=theta)
            if res: all_results[name] = res
    elif args.tabular:
        # User explicitly passed --tabular domains even with --use-jar
        print("  Note: --use-jar set — skipping Python Landmark tabular runs")

    # PDDL with JAR
    if args.pddl_dataset and args.use_jar:
        jar = str(Path(args.jar).resolve())
        print(f"\n  [PDDL dataset: {args.pddl_dataset}  max={args.max_per_obs}/level  θ={theta}]")
        for domain in args.pddl_domains:
            ddir = Path(args.pddl_dataset) / domain
            if not ddir.exists():
                print(f"  [skip] domain dir not found: {ddir}")
                continue
            # Use run_jar_domain from landmark_jar.py — single authoritative JAR caller
            res = run_jar_domain(
                domain_name = domain,
                domain_dir  = str(ddir),
                jar_path    = jar,
                modes       = MODES,
                max_per_obs = args.max_per_obs,
                threshold   = theta,
                timeout     = args.timeout,
            )
            if res: all_results[f"PDDL-{domain}"] = res

    # ── Python Landmark on PDDL (comparison with JAR) ───────────────────
    if getattr(args, "python_landmark", False) and args.pddl_dataset:
        for domain in args.pddl_domains:
            ddir = Path(args.pddl_dataset) / domain
            if not ddir.exists(): continue
            res = run_python_landmark_pddl(
                domain, str(ddir),
                max_per_obs = args.max_per_obs,
                threshold   = theta,
            )
            if res: all_results[f"PY-{domain}"] = res

    print_full_table(all_results)
    save_results(out_dir, all_results, theta)
    print(f"\n  Total time for θ={theta}: {time.time()-t_start:.1f}s")
    return all_results


def main():
    p = argparse.ArgumentParser(
        description="Paper 1 Replication — Pereira, Oren & Meneguzzi (2020)")
    p.add_argument("--tabular",      nargs="*", default=TABULAR_DOMAINS)
    p.add_argument("--pddl-dataset", default=None)
    p.add_argument("--pddl-domains", nargs="+", default=ALL_PDDL_DOMAINS)
    p.add_argument("--max-per-obs",  type=int,  default=20)
    p.add_argument("--jar",          default="goalrecognizer1.2.jar")
    p.add_argument("--use-jar",      action="store_true")
    p.add_argument("--episodes",     type=int,  default=50)
    p.add_argument("--seed",         type=int,  default=42)
    p.add_argument("--out",          default="results/paper1")
    p.add_argument("--threshold",    type=float, default=0.0,
                   help="Single threshold value")
    p.add_argument("--python-landmark", action="store_true",
                   help="Also run Python Landmark (RPG) on PDDL domains")
    p.add_argument("--theta-sweep",  action="store_true",
                   help="Run θ=0.0, 0.1, 0.2 sweep (replicates Table 2)")
    p.add_argument("--timeout",      type=int, default=120,
                   help="JAR timeout per problem in seconds")
    p.add_argument("--quick",        action="store_true",
                   help="10 episodes, 5 files/level, fast mode")
    args = p.parse_args()

    if args.quick:
        args.episodes    = 10
        args.max_per_obs = 5
        args.timeout     = 30

    if args.theta_sweep:
        for theta in [0.0, 0.1, 0.2]:
            run_one_theta(args, theta)
    else:
        run_one_theta(args, args.threshold)


if __name__ == "__main__":
    main()