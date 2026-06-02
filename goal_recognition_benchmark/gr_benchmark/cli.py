#!/usr/bin/env python
# gr_benchmark/cli.py
"""
Command-line interface for the Goal Recognition Benchmark.

Usage
-----
    gr-benchmark list-envs
    gr-benchmark list-recognisers
    gr-benchmark check  --env FourRooms --recogniser Landmark-hgc
    gr-benchmark run    --env FourRooms --recogniser Landmark-hgc --extractor BFS
    gr-benchmark run    --env FourRooms --recogniser GRAQL-KL --episodes 500
    gr-benchmark run    --config experiment.yaml
    gr-benchmark plot   results/experiment.csv --output plots/
    gr-benchmark serve  --port 8000

Recogniser names
----------------
    GRAQL-KL          GRAQL-maxutil      GRAQL-DivPoint    GRAQL-DRACO
    Landmark-hgc      Landmark-huniq     Landmark-filter
    Landmark-hgc-JAR  Landmark-huniq-JAR Landmark-filter-JAR
    Random

Extractor flag  (Landmark only)
--------------------------------
    --extractor BFS   BFS path-intersection state landmarks (default, tabular)
    --extractor RPG   Relaxed Planning Graph fact landmarks (Python port)
    --extractor JAR   goalrecognizer1.2.jar (exact Paper 1 results)

Install
-------
    pip install -e .
"""
import argparse
import inspect
import os
import sys
import time


# ── Train dispatcher ─────────────────────────────────────────────────────────
# runner.py always calls rec.train(env_name, goal_set, env).
# GRAQL expects train(goal_set).
# Landmark expects train(env_name, goal_set, env).
# We normalise here before passing to runner.

def _normalise_train(rec):
    """
    Wrap rec.train to handle all calling conventions:
      runner.run  calls: train(env_name, goal_set, env)   — 3 args
      graql.recognise calls: train(goal_set, initial_state) — 2 args
      original GRAQL:  train(goal_set)                    — 1 arg
      original Landmark: train(domain_name, goal_set, env) — 3 args
      JARLandmarkRecogniser: no train() — skip
    """
    # JARLandmarkRecogniser has no train method — add a no-op
    if not hasattr(rec, 'train'):
        rec.train = lambda *a, **kw: None
        return rec

    orig   = rec.train
    sig    = inspect.signature(orig)
    params = [p for p in sig.parameters if p != 'self']
    n      = len(params)

    def _train(*args, **kwargs):
        nargs = len(args)
        if n <= 1:
            orig(args[0])
        elif n == 2:
            orig(args[0], args[1]) if nargs >= 2 else orig(args[0])
        else:
            orig(args[0], args[1], args[2]) if nargs >= 3 else orig(*args, **kwargs)

    rec.train = _train
    return rec


# ── Environment builder ───────────────────────────────────────────────────────

# All 15 Pereira 2020 PDDL domains — handled directly by JAR
PDDL_DOMAINS = {
    "blocks-world", "easy-ipc-grid", "logistics", "depots",
    "driverlog", "ferry", "kitchen", "campus", "zeno-travel",
    "rovers", "satellite", "miconic", "dwr", "sokoban",
    "intrusion-detection",
}

def _build_env(name: str):
    if name in PDDL_DOMAINS:
        return None  # no Python env needed — JAR handles PDDL directly
    from gr_benchmark.environments import (
        make_open_grid, make_maze_grid, make_3block_world,
        make_four_rooms, make_hanoi, make_frozen_lake, make_taxi,
    )

    dispatch = {
        "GridOpen":    lambda: make_open_grid(5),
        "GridMaze":    lambda: make_maze_grid(),
        "BlocksWorld": lambda: make_3block_world(),
        "FourRooms":   lambda: make_four_rooms(),
        "Hanoi":       lambda: make_hanoi(n_disks=3),
        "FrozenLake":  lambda: make_frozen_lake(size=4),
        "Taxi":        lambda: make_taxi(),
        "SkGrid":      lambda: make_open_grid(5),
    }

    # PDDLGym environments
    try:
        import warnings, gym as _gym
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from gr_benchmark.environments import make_pddlgym_blocks
        dispatch["PDDLGymBlocks"] = lambda: make_pddlgym_blocks()
        dispatch["Blocks"]        = lambda: make_pddlgym_blocks()
    except Exception:
        pass

    if name not in dispatch:
        print(f"❌  Unknown environment '{name}'. Available: {sorted(dispatch.keys())}")
        sys.exit(1)
    return dispatch[name]()


# ── Recogniser builder ────────────────────────────────────────────────────────

def _build_recogniser(name: str, env,
                      episodes:  int   = 1000,
                      extractor: str   = "BFS",
                      jar_path:  str   = "goalrecognizer1.2.jar",
                      threshold: float = 0.0):

    from gr_benchmark.recognisers import GRAQLRecogniser, LandmarkRecogniser
    from gr_benchmark.recognisers.random_baseline import RandomRecogniser

    # GRAQL family
    graql = {
        "GRAQL-KL":       "kl",
        "GRAQL-maxutil":  "maxutil",
        "GRAQL-DivPoint": "divpoint",
        "GRAQL-DRACO":    "draco",
    }
    if name in graql:
        return _normalise_train(GRAQLRecogniser(env, measure=graql[name],
                                                n_episodes=episodes))

    # Landmark + JAR
    jar_modes = {
        "Landmark-hgc-JAR":    "hgc",
        "Landmark-huniq-JAR":  "huniq",
        "Landmark-filter-JAR": "filter",
    }
    if name in jar_modes:
        # JARLandmarkRecogniser uses recognise_tar() not recognise()
        # Return a sentinel — _run_one will detect and use run_jar_domain()
        from gr_benchmark.recognisers.landmark_jar import JARLandmarkRecogniser
        rec = JARLandmarkRecogniser(jar_path=jar_path, mode=jar_modes[name],
                                     threshold=threshold)
        rec._is_jar   = True
        rec._jar_mode = jar_modes[name]
        rec.train     = lambda *a, **kw: None
        return rec

    # Landmark + Python extractor
    lm_modes = {
        "Landmark-hgc":    "hgc",
        "Landmark-huniq":  "huniq",
        "Landmark-filter": "filter",
    }
    if name in lm_modes:
        rec = LandmarkRecogniser(env, mode=lm_modes[name],
                                  threshold=threshold, extractor=extractor)
        return _normalise_train(rec)

    if name == "Random":
        return _normalise_train(RandomRecogniser())

    print(f"❌  Unknown recogniser '{name}'. Run: gr-benchmark list-recognisers")
    sys.exit(1)


# ── Default goals ─────────────────────────────────────────────────────────────

def _default_goals(env_name: str, env):
    from gr_benchmark.environments import (
        make_four_rooms_goals, make_hanoi_goals,
        make_frozen_lake_goals, make_taxi_goals,
        make_standard_goals_3block,
    )

    if env_name in ("GridOpen", "GridMaze", "SkGrid"):
        size = env.grid_size
        gs = [(size-1, size-1), (0, size-1), (size-1, 0), (size//2, size//2)]
        return (0, 0), gs[0], gs

    if env_name == "BlocksWorld":
        return make_standard_goals_3block()
    if env_name == "FourRooms":
        return make_four_rooms_goals(env)
    if env_name == "Hanoi":
        return make_hanoi_goals(env)
    if env_name == "FrozenLake":
        return make_frozen_lake_goals(env)
    if env_name == "Taxi":
        return make_taxi_goals()

    if env_name in ("Blocks", "PDDLGymBlocks"):
        try:
            import warnings, gym as _gym
            goals = set()
            start_obs = None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(15):
                    obs, _ = env._env.reset()
                    if start_obs is None:
                        start_obs = obs
                    goals.add(obs.goal)
            goals = list(goals)[:6]
            start_key = env._obs_to_key(start_obs)
            return start_key, goals[0], goals
        except Exception as ex:
            raise ValueError(f"Cannot get goals for {env_name}: {ex}")

    raise ValueError(f"No default goals for '{env_name}'")


# ── Subcommands ───────────────────────────────────────────────────────────────

def cmd_list_envs(args):
    from gr_benchmark.capabilities import registry
    print("\n  Goal Recognition Benchmark — Environments\n")
    print(f"  {'Name':<20} {'Tier':<6} {'States':<10} {'Goal type':<12} Notes")
    print("  " + "─" * 72)
    for n, e in sorted(registry._environments.items()):
        tier  = "Tier 2" if e.has_optimal_plan else "Tier 1"
        notes = e.notes[0][:45] if e.notes else ""
        print(f"  {n:<20} {tier:<6} {e.state_space:<10} {e.goal_type:<12} {notes}")
    print()


def cmd_list_recognisers(args):
    from gr_benchmark.capabilities import registry
    print("\n  Goal Recognition Benchmark — Recognisers\n")
    print(f"  {'Name':<25} {'Family':<12} Notes")
    print("  " + "─" * 72)
    for n, r in sorted(registry._recognisers.items()):
        notes = r.notes[0][:45] if r.notes else ""
        print(f"  {n:<25} {r.family:<12} {notes}")

    print("\n  Extractor variants  (use --extractor with any Landmark recogniser):")
    variants = [
        ("Landmark-hgc",        "BFS", "BFS state-intersection (tabular, default)"),
        ("Landmark-hgc",        "RPG", "RPG fact-level landmarks (Python port)"),
        ("Landmark-hgc-JAR",    "JAR", "goalrecognizer1.2.jar — exact Paper 1"),
        ("Landmark-huniq",      "BFS", "BFS state-intersection (tabular, default)"),
        ("Landmark-huniq",      "RPG", "RPG fact-level landmarks (Python port)"),
        ("Landmark-huniq-JAR",  "JAR", "goalrecognizer1.2.jar — exact Paper 1"),
        ("Landmark-filter-JAR", "JAR", "filter mode, original JAR"),
    ]
    print(f"  {'Name':<25} {'Ext':<6} Notes")
    print("  " + "─" * 72)
    for n, e, d in variants:
        print(f"  {n:<25} {e:<6} {d}")
    print()


def cmd_check(args):
    from gr_benchmark.capabilities import preflight_check
    errors = preflight_check(args.recogniser, args.env, verbose=True)
    sys.exit(1 if errors else 0)


def _run_one(env_name, recogniser_name, extractor, episodes, n_problems,
             obs_str, noise_str, seed, jar_path, threshold, output,
             no_plots, plot_format, pddl_dataset=None):
    """Core experiment runner — shared by cmd_run and config path."""
    from gr_benchmark.experiments.runner import ExperimentRunner
    from gr_benchmark.metrics import BenchmarkReporter, compute_summary_table
    from gr_benchmark.recognisers.landmark_jar import run_jar_domain
    import os

    obs_levels  = [float(x) for x in obs_str.split(",")]
    noise_rates = [float(x) for x in noise_str.split(",")]

    # ── Pereira PDDL domain ──────────────────────────────────────────────────
    if env_name in PDDL_DOMAINS:
        if not pddl_dataset:
            print("❌  --pddl-dataset required for Pereira PDDL domains")
            return

        domain_dir = os.path.join(pddl_dataset, env_name)
        if not os.path.isdir(domain_dir):
            print(f"❌  Domain dir not found: {domain_dir}")
            return

        # ── Path A: JAR recogniser (exact Paper 1) ────────────────────────────
        if "JAR" in recogniser_name:
            jar_mode = ("huniq"  if "huniq"  in recogniser_name else
                        "filter" if "filter" in recogniser_name else "hgc")
            print(f"\n  Running: {recogniser_name} on {env_name}")
            print(f"  Dataset:     {domain_dir}")
            print(f"  Problems:    {n_problems}/obs level  θ={threshold}")
            print(f"  Extractor:   RPG (via JAR)\n")
            results = run_jar_domain(
                domain_name = env_name,
                domain_dir  = domain_dir,
                jar_path    = jar_path,
                modes       = [jar_mode],
                max_per_obs = n_problems,
                threshold   = threshold,
                timeout     = 120,
            )
            if results:
                _print_jar_results(results, env_name, jar_mode)
                if output:
                    os.makedirs(output, exist_ok=True)
                    _save_jar_results(results, env_name, jar_mode, output)
            return results

        # ── Path B: Python Landmark on PDDL (BFS or RPG) ─────────────────────
        if recogniser_name.startswith("Landmark"):
            from gr_benchmark.environments.pddl_environment import load_pddl_problem
            from gr_benchmark.recognisers.landmark import LandmarkRecogniser
            from gr_benchmark.gr_interface import ObsAdapter, LandmarkAdapter
            from collections import defaultdict
            from pathlib import Path as _Path
            import time as _time

            mode = ("huniq"  if "huniq"  in recogniser_name else
                    "filter" if "filter" in recogniser_name else "hgc")
            print(f"\n  Running: {recogniser_name} on {env_name}")
            print(f"  Dataset:     {domain_dir}")
            print(f"  Problems:    {n_problems}/obs level  θ={threshold}")
            ext_label = "Python RPG (landmark_extractor)" if extractor.upper() == "RPG" else "Python BFS"
            print(f"  Extractor:   {ext_label}\n")

            OBS_DIRS = {"10":0.10,"30":0.30,"50":0.50,"70":0.70,"100":1.00}
            by_obs = {}
            for d, pct in OBS_DIRS.items():
                subdir = _Path(domain_dir) / d
                if subdir.exists():
                    tars = sorted(subdir.glob("*.tar.bz2"))[:n_problems]
                    if tars:
                        by_obs[pct] = tars

            if not by_obs:
                print(f"❌  No tar.bz2 files found in {domain_dir}")
                return

            data = defaultdict(lambda: {"correct":0,"total":0,"spread":0.0,"rt":0.0})
            t0   = _time.time()

            for obs_pct, tars in sorted(by_obs.items()):
                for tar in tars:
                    try:
                        env, init, true_goal, goal_set, obs_actions, _ = \
                            load_pddl_problem(str(tar))
                        # Pass extractor so RPG actually runs for PDDL
                        rec = LandmarkRecogniser(env, mode=mode,
                                                  threshold=threshold,
                                                  extractor=extractor)
                        adapter = ObsAdapter(env)
                        problem = adapter.from_pddl_data(
                            init, true_goal, goal_set, obs_actions, obs_pct)
                        result = rec.recognise(problem)
                        data[obs_pct]["correct"] += int(result.correct)
                        data[obs_pct]["spread"]  += result.spread() if hasattr(result,'spread') else 1
                        data[obs_pct]["rt"]      += result.runtime_ms
                        data[obs_pct]["total"]   += 1
                    except Exception as e:
                        data[obs_pct]["total"] += 1

            elapsed = _time.time() - t0
            print(f"  ✅  Done in {elapsed:.1f}s")
            print(f"\n  {'Obs':>5}  {'Acc':>6}  {'Spread':>7}")
            print("  " + "─"*24)
            total_c = total_n = 0
            for obs_pct in sorted(data.keys()):
                d = data[obs_pct]
                n = d["total"]; c = d["correct"]
                acc = c/n if n else 0
                spd = d["spread"]/n if n else 0
                bar = "█" * int(acc*20)
                print(f"  {int(obs_pct*100):>4}%  {bar:<20} {acc:.1%}")
                total_c += c; total_n += n
            avg = total_c/total_n if total_n else 0
            print(f"\n  Overall: {avg:.1%}  ({total_n} problems)")

            if output:
                import csv
                os.makedirs(output, exist_ok=True)
                csv_path = os.path.join(output, f"{env_name}_{recogniser_name}_{mode}.csv")
                with open(csv_path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["method","domain","obs_level","accuracy","spread","n"])
                    for obs_pct, d in sorted(data.items()):
                        n = d["total"]
                        w.writerow([recogniser_name, env_name, int(obs_pct*100),
                                    round(d["correct"]/n,3) if n else 0,
                                    round(d["spread"]/n,2) if n else 0, n])
                print(f"  CSV: {csv_path}")
            return dict(data)

        print(f"❌  {recogniser_name} not supported on PDDL domains.")
        print(f"    Use Landmark-hgc-JAR, Landmark-huniq-JAR, or Landmark-hgc/huniq/filter")
        return

    # ── Standard Python environment ───────────────────────────────────────────
    print(f"\n  Building environment:  {env_name}")
    env = _build_env(env_name)

    print(f"  Building recogniser:   {recogniser_name}  [extractor={extractor}]")
    rec = _build_recogniser(recogniser_name, env,
                             episodes=episodes,
                             extractor=extractor,
                             jar_path=jar_path,
                             threshold=threshold)

    start, true_goal, goal_set = _default_goals(env_name, env)

    print(f"\n  Running: {recogniser_name} on {env_name}")
    print(f"  Episodes:    {episodes}")
    print(f"  Obs levels:  {obs_levels}")
    print(f"  Noise rates: {noise_rates}")
    print(f"  Extractor:   {extractor}\n")

    # JAR recognisers use a different pipeline — tar.bz2 files directly
    if getattr(rec, '_is_jar', False):
        if not pddl_dataset:
            print("❌  --pddl-dataset required for JAR recognisers")
            return
        from gr_benchmark.recognisers.landmark_jar import run_jar_domain
        import os
        domain_dir = os.path.join(pddl_dataset,
                                   _env_to_pddl_domain(env_name))
        jar_results = run_jar_domain(
            domain_name   = env_name,
            domain_dir    = domain_dir,
            jar_path      = jar_path,
            modes         = [rec._jar_mode],
            max_per_obs   = n_problems,
            threshold     = threshold,
            timeout       = 60,
        )
        if jar_results:
            _print_jar_results(jar_results, env_name, rec._jar_mode)
            if output:
                os.makedirs(output, exist_ok=True)
                _save_jar_results(jar_results, env_name, rec._jar_mode, output)
        return jar_results

    t0     = time.time()
    runner = ExperimentRunner(env, [rec], n_episodes=n_problems, seed=seed)
    results = runner.run(start, true_goal, goal_set,
                         obs_levels=obs_levels, noise_rates=noise_rates)
    elapsed = time.time() - t0

    summary = compute_summary_table(results)
    print(f"\n  ✅  Done in {elapsed:.1f}s")
    print(f"  Accuracy:  {summary['accuracy']:.1%}")
    print(f"  Spread:    {summary['spread']:.2f}")
    print(f"  Runtime:   {summary['avg_runtime_ms']:.2f}ms/episode")
    print("\n  By observability:")
    for obs, acc in sorted(summary["by_observability"].items()):
        bar = "█" * int(acc * 20)
        print(f"    {obs:.0%}  {bar:<20}  {acc:.1%}")

    if output:
        os.makedirs(output, exist_ok=True)
        reporter = BenchmarkReporter(output_dir=output)
        label    = f"{env_name}_{recogniser_name}_{extractor}"
        table    = reporter.accuracy_table(results, group_by="observability")
        reporter.save_table(table, f"{label}_accuracy.csv")
        print(f"\n  CSV: {output}/{label}_accuracy.csv")

        if not no_plots:
            _make_plots(results, env_name, recogniser_name,
                        extractor, output, plot_format)
        print(f"  Saved to: {output}/")
    print()
    return results



def _env_to_pddl_domain(env_name: str) -> str:
    """Map CLI env name to Pereira dataset folder name."""
    mapping = {
        "Blocks":      "blocks-world",
        "PDDLGymBlocks": "blocks-world",
        "SkGrid":      "easy-ipc-grid",
        "GridOpen":    "easy-ipc-grid",
    }
    return mapping.get(env_name, env_name.lower().replace(" ", "-"))


def _print_jar_results(results: dict, domain: str, mode: str):
    """Print JAR results. results = {mode: {obs_pct: {correct,total,...}}}"""
    # run_jar_domain returns {mode: {obs_pct: data}}
    # Get the data for our mode
    if mode in results:
        data = results[mode]
    elif results:
        # fallback: use first key
        data = next(iter(results.values()))
    else:
        print("  No results.")
        return

    print(f"\n  ✅  JAR results for {domain} ({mode})")
    total_correct = total_n = 0
    for obs_pct in sorted(data.keys()):
        d   = data[obs_pct]
        n   = d.get("total", 0)
        c   = d.get("correct", 0)
        acc = c / n if n > 0 else 0.0
        bar = "█" * int(acc * 20)
        print(f"    {int(obs_pct*100):>4}%  {bar:<20}  {acc:.1%}")
        total_correct += c; total_n += n
    avg = total_correct / total_n if total_n else 0.0
    print(f"\n  Overall accuracy: {avg:.1%}  ({total_n} problems)")


def _save_jar_results(results: dict, domain: str, mode: str, output: str):
    """Save JAR results to CSV. results = {mode: {obs_pct: data}}"""
    import csv, os, time
    data = results.get(mode, next(iter(results.values()), {}))
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, f"{domain}_JAR-{mode}_{int(time.time())}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "method", "obs_level", "accuracy", "spread", "n"])
        for obs_pct, d in sorted(data.items()):
            n   = d.get("total", 0)
            acc = d.get("correct", 0) / n if n > 0 else 0.0
            spd = d.get("spread",  0) / n if n > 0 else 0.0
            w.writerow([domain, f"JAR-{mode}", int(obs_pct*100), round(acc,3),
                        round(spd,2), n])
    print(f"  CSV: {path}")


def cmd_run(args):
    if args.config:
        _run_from_config(args.config)
        return

    if not args.env or not args.recogniser:
        print("❌  Provide --env and --recogniser, or --config.")
        sys.exit(1)

    _run_one(
        env_name        = args.env,
        recogniser_name = args.recogniser,
        extractor       = args.extractor,
        episodes        = args.episodes,
        n_problems      = args.n_problems,
        obs_str         = args.obs,
        noise_str       = args.noise,
        seed            = args.seed,
        jar_path        = args.jar,
        threshold       = args.threshold,
        output          = args.output,
        no_plots        = args.no_plots,
        plot_format     = args.plot_format,
        pddl_dataset    = args.pddl_dataset,
    )


def _run_from_config(config_path: str):
    try:
        from gr_benchmark.config.schema import load_config
    except ImportError:
        print("❌  gr_benchmark/config/schema.py not found.")
        print("    Copy config_schema.py to gr_benchmark/config/schema.py")
        sys.exit(1)

    configs = load_config(config_path)
    print(f"\n  Loaded {len(configs)} experiment(s) from {config_path}\n")
    for cfg in configs:
        print(f"  ── {cfg.name} " + "─" * max(1, 45 - len(cfg.name)))
        # Map config domain → recogniser name
        rec_name = cfg.recogniser
        if cfg.recogniser == "Landmark":
            if cfg.extractor == "JAR":
                rec_name = f"Landmark-{cfg.mode}-JAR"
            else:
                rec_name = f"Landmark-{cfg.mode}"
        elif cfg.recogniser == "GRAQL":
            rec_name = f"GRAQL-{cfg.mode}"

        obs_str   = ",".join(str(o / 100 if o > 1 else o) for o in cfg.obs_levels)
        noise_str = ",".join(str(n) for n in cfg.noise_rates)

        _run_one(
            env_name        = cfg.domain,
            recogniser_name = rec_name,
            extractor       = cfg.extractor,
            episodes        = cfg.episodes,
            n_problems      = 10,
            obs_str         = obs_str,
            noise_str       = noise_str,
            seed            = cfg.seeds[0] if cfg.seeds else 42,
            jar_path        = cfg.jar_path,
            threshold       = cfg.threshold,
            output          = cfg.out,
            no_plots        = not cfg.plots,
            plot_format     = cfg.plot_formats[0] if cfg.plot_formats else "png",
        )


def _make_plots(results, env_name, recogniser_name, extractor, out_dir, fmt):
    try:
        import pandas as pd
        from gr_benchmark.plotting.plots import accuracy_vs_obs, spread_vs_obs

        def _f1(r):
            tp = int(r.correct); fp = r.spread() - tp; fn = 1 - tp
            p = tp / max(tp+fp,1); rc = tp / max(tp+fn,1)
            return 2*p*rc/(p+rc) if p+rc else 0.0

        rows = [{
            "method":    recogniser_name,
            "extractor": extractor,
            "domain":    env_name,
            "obs_level": int(r.observability * 100),
            "accuracy":  int(r.correct),
            "f1":        _f1(r),
            "spread":    r.spread(),
            "runtime_ms": r.runtime_ms,
        } for r in results]

        df = pd.DataFrame(rows)
        plot_dir = os.path.join(out_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        accuracy_vs_obs(df, env_name,
                        os.path.join(plot_dir, f"{env_name}_accuracy"),
                        formats=[fmt])
        spread_vs_obs(df, env_name,
                      os.path.join(plot_dir, f"{env_name}_spread"),
                      formats=[fmt])
        print(f"  Plots: {plot_dir}/")
    except Exception as ex:
        print(f"  ⚠️  Plot error: {ex}")


def cmd_plot(args):
    try:
        import pandas as pd
        from gr_benchmark.plotting.plots import accuracy_vs_obs, spread_vs_obs
    except ImportError as e:
        print(f"❌  {e}  — install: pip install matplotlib pandas")
        sys.exit(1)
    if not os.path.exists(args.csv):
        print(f"❌  File not found: {args.csv}")
        sys.exit(1)

    df = pd.read_csv(args.csv)
    domain  = args.domain or "Results"
    out_dir = args.output or os.path.join(os.path.dirname(os.path.abspath(args.csv)), "plots")
    os.makedirs(out_dir, exist_ok=True)

    # Handle two CSV formats:
    # 1. Long format (our _make_plots): columns method, obs_level, accuracy, f1, spread
    # 2. Pivot format (BenchmarkReporter): columns = recogniser names, index = obs%
    if "method" not in df.columns:
        # Convert pivot format to long format
        # Index is obs level (e.g. "10%"), columns are recogniser names
        df = df.reset_index()
        id_col = df.columns[0]  # observability column
        rows = []
        for _, row in df.iterrows():
            obs_str = str(row[id_col]).replace("%","").strip()
            try:
                obs = int(float(obs_str))
            except ValueError:
                obs = 0
            for col in df.columns[1:]:
                val_str = str(row[col]).replace("%","").strip()
                try:
                    val = float(val_str)
                except (ValueError, TypeError):
                    continue  # skip non-numeric columns
                rows.append({
                    "method":    col,
                    "obs_level": obs,
                    "accuracy":  val,
                    "f1":        val,
                    "spread":    1.0,
                    "domain":    domain,
                })
        df = pd.DataFrame(rows)

    domain = args.domain or (df["domain"].iloc[0] if "domain" in df.columns else "Results")

    accuracy_vs_obs(df, domain,
                    os.path.join(out_dir, f"{domain}_accuracy"),
                    formats=[args.format])
    spread_vs_obs(df, domain,
                  os.path.join(out_dir, f"{domain}_spread"),
                  formats=[args.format])
    print(f"  Plots saved to: {out_dir}/")


def cmd_serve(args):
    try:
        import uvicorn
    except ImportError:
        print("\n  ❌  Install: pip install -e \".[web]\"\n")
        sys.exit(1)
    try:
        from gr_benchmark.server.api import app
        print(f"\n  🚀  REST API  →  http://localhost:{args.port}/docs\n")
    except ImportError:
        try:
            from gr_benchmark.serve1 import app
            print(f"\n  🚀  Dashboard  →  http://localhost:{args.port}\n")
        except ImportError:
            print("\n  ❌  No server module found. Install: pip install -e \".[web]\"\n")
            sys.exit(1)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.dev)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        prog="gr-benchmark",
        description="Goal Recognition Benchmark CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  gr-benchmark list-envs
  gr-benchmark list-recognisers

  gr-benchmark run --env FourRooms   --recogniser Landmark-hgc    --extractor BFS
  gr-benchmark run --env FourRooms   --recogniser Landmark-hgc    --extractor RPG
  gr-benchmark run --env Blocks      --recogniser Landmark-hgc-JAR --jar goalrecognizer1.2.jar
  gr-benchmark run --env FourRooms   --recogniser GRAQL-KL        --episodes 500
  gr-benchmark run --env BlocksWorld --recogniser Landmark-huniq

  gr-benchmark run --config experiment.yaml

  gr-benchmark plot  results/FourRooms_Landmark-hgc_BFS_accuracy.csv
  gr-benchmark serve --port 8000
        """,
    )
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    sub.add_parser("list-envs",        help="List all registered environments")
    sub.add_parser("list-recognisers", help="List all registered recognisers")

    pk = sub.add_parser("check", help="Pre-flight compatibility check")
    pk.add_argument("--env",        required=True)
    pk.add_argument("--recogniser", required=True)

    pr = sub.add_parser("run", help="Run a benchmark experiment")
    pr.add_argument("--env",          default=None)
    pr.add_argument("--recogniser",   default=None)
    pr.add_argument("--extractor",    default="BFS", choices=["BFS","RPG","JAR"],
                    help="Landmark extractor (default: BFS)")
    pr.add_argument("--episodes",     type=int,   default=1000)
    pr.add_argument("--n-problems",   type=int,   default=10,   dest="n_problems")
    pr.add_argument("--obs",          default="0.1,0.3,0.5,0.7,1.0")
    pr.add_argument("--noise",        default="0.0,0.1")
    pr.add_argument("--seed",         type=int,   default=42)
    pr.add_argument("--threshold",    type=float, default=0.0)
    pr.add_argument("--jar",          default="goalrecognizer1.2.jar")
    pr.add_argument("--pddl-dataset", default=None, dest="pddl_dataset")
    pr.add_argument("--output",       default=None)
    pr.add_argument("--no-plots",     action="store_true", dest="no_plots")
    pr.add_argument("--plot-format",  default="png",
                    choices=["png","svg","pdf"], dest="plot_format")
    pr.add_argument("--config",       default=None,
                    help="YAML config file (overrides all other flags)")

    pp = sub.add_parser("plot", help="Generate plots from a results CSV")
    pp.add_argument("csv")
    pp.add_argument("--output", "-o", default=None)
    pp.add_argument("--format",       default="png", choices=["png","svg","pdf"])
    pp.add_argument("--domain",       default=None)

    ps = sub.add_parser("serve", help="Launch REST API / dashboard")
    ps.add_argument("--host",  default="127.0.0.1")
    ps.add_argument("--port",  type=int, default=8000)
    ps.add_argument("--dev",   action="store_true")

    args = p.parse_args()

    dispatch = {
        "list-envs":        cmd_list_envs,
        "list-recognisers": cmd_list_recognisers,
        "check":            cmd_check,
        "run":              cmd_run,
        "plot":             cmd_plot,
        "serve":            cmd_serve,
    }

    if not args.command:
        p.print_help()
        sys.exit(0)

    dispatch[args.command](args)


if __name__ == "__main__":
    main()