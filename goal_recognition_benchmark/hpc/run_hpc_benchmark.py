#!/usr/bin/env python
# hpc/run_hpc_benchmark.py
# Large-scale benchmark script for Maxwell HPC cluster.
# Supports command-line arguments for SLURM array jobs.

import argparse
import os
import time
import pandas as pd

from gr_benchmark.environments import (
    make_open_grid, make_maze_grid,
    make_3block_world, make_standard_goals_3block,
)
from gr_benchmark.recognisers  import (
    LandmarkRecogniser, GRAQLRecogniser,
    GRAQLKLRecogniser, GRAQLDivPointRecogniser,
)
from gr_benchmark.experiments  import ExperimentRunner
from gr_benchmark.metrics      import (
    BenchmarkReporter, compute_summary_table,
    compute_online_recognition,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Goal Recognition Benchmark — HPC version"
    )
    parser.add_argument("--n_episodes",  type=int,   default=100,
                        help="Episodes per (obs, noise) condition")
    parser.add_argument("--n_training",  type=int,   default=10000,
                        help="Q-learning training episodes per goal")
    parser.add_argument("--seed",        type=int,   default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--output_dir",  type=str,   default="results_hpc",
                        help="Directory for results and plots")
    parser.add_argument("--domain",      type=str,   default="all",
                        choices=["grid_open", "grid_maze", "blocks", "all"],
                        help="Which domain to run (use 'all' for full benchmark)")
    parser.add_argument("--recogniser",  type=str,   default="all",
                        choices=["landmark", "graql_maxutil", "graql_kl",
                                 "graql_divpoint", "all"],
                        help="Which recogniser to run")
    return parser.parse_args()


def build_recognisers(env, args, tag: str) -> list:
    """Build recogniser list based on --recogniser flag."""
    all_recs = {
        "landmark":       [
            LandmarkRecogniser(env, mode="huniq"),
            LandmarkRecogniser(env, mode="hgc"),
        ],
        "graql_maxutil":  [GRAQLRecogniser(env,      n_episodes=args.n_training)],
        "graql_kl":       [GRAQLKLRecogniser(env,    n_episodes=args.n_training)],
        "graql_divpoint": [GRAQLDivPointRecogniser(env, n_episodes=args.n_training)],
    }
    if args.recogniser == "all":
        recs = []
        for v in all_recs.values():
            recs.extend(v)
        return recs
    return all_recs[args.recogniser]


def run_domain(name, env, start, true_goal, goal_set, args, reporter):
    """Run full benchmark for one domain. Returns list of results."""
    print(f"\n{'='*60}")
    print(f"Domain: {name}")
    print(f"{'='*60}")

    recognisers = build_recognisers(env, args, name)
    runner      = ExperimentRunner(
        env, recognisers,
        n_episodes = args.n_episodes,
        seed       = args.seed,
    )

    t0      = time.time()
    results, _ = runner.run_and_report(start, true_goal, goal_set)
    elapsed = time.time() - t0
    print(f"\n  Wall time: {elapsed:.1f}s")

    # Save domain tables
    acc_table = reporter.accuracy_table(results, group_by="observability")
    reporter.save_table(acc_table, f"{name}_accuracy_by_obs.csv")

    noise_table = reporter.accuracy_table(results, group_by="noise_rate")
    reporter.save_table(noise_table, f"{name}_accuracy_by_noise.csv")

    summary = reporter.summary_table(results)
    reporter.save_table(summary, f"{name}_summary.csv")

    # Save domain plots
    reporter.plot_early_recognition(
        results,
        title    = f"Early Recognition — {name}",
        filename = f"{name}_early_recognition.png",
    )
    reporter.plot_noise_robustness(
        results,
        title    = f"Noise Robustness — {name}",
        filename = f"{name}_noise_robustness.png",
    )

    # Online recognition curves (full obs, no noise)
    print(f"\n  Computing online recognition curves for {name}...")
    curves = {}
    for rec in recognisers:
        curves[rec.name] = compute_online_recognition(
            env, rec, start, true_goal, goal_set,
            n_episodes = min(args.n_episodes, 50),
            seed       = args.seed,
        )
    reporter.plot_online_recognition(
        curves,
        title    = f"Online Recognition — {name}",
        filename = f"{name}_online_recognition.png",
    )

    return results


def main():
    args = parse_args()
    print("=" * 60)
    print("GOAL RECOGNITION BENCHMARK — HPC RUN")
    print(f"  Episodes per condition: {args.n_episodes}")
    print(f"  Training episodes:      {args.n_training}")
    print(f"  Seed:                   {args.seed}")
    print(f"  Output:                 {args.output_dir}/")
    print("=" * 60)

    reporter    = BenchmarkReporter(output_dir=args.output_dir)
    all_results = []

    domains = {
        "grid_open":  (make_open_grid(5),    (0,0), (4,4), [(4,4),(0,4),(4,0),(2,2)]),
        "grid_maze":  (make_maze_grid(),     (0,0), (4,4), [(4,4),(0,3),(4,0),(2,4)]),
        "blocks":     None,    # handled separately below
    }

    run_domains = list(domains.keys()) if args.domain == "all" else [args.domain]

    for domain_name in run_domains:
        if domain_name == "blocks":
            env   = make_3block_world()
            start, true_goal, goal_set = make_standard_goals_3block()
        else:
            env, start, true_goal, goal_set = domains[domain_name]

        results = run_domain(
            domain_name, env, start, true_goal, goal_set, args, reporter
        )
        all_results.extend(results)

    # Combined cross-domain summary
    if len(run_domains) > 1:
        print("\n" + "=" * 60)
        print("COMBINED SUMMARY")
        print("=" * 60)

        rows = []
        rec_names = sorted(set(r.recogniser for r in all_results))
        dom_names = sorted(set(r.domain     for r in all_results))

        for dom in dom_names:
            for rec in rec_names:
                subset = [r for r in all_results
                          if r.domain == dom and r.recogniser == rec]
                if not subset:
                    continue
                s = compute_summary_table(subset)
                rows.append({
                    "Domain":       dom,
                    "Recogniser":   rec,
                    "Accuracy":     f"{s['accuracy']:.1%}",
                    "Spread":       f"{s['spread']:.2f}",
                    "Runtime (ms)": f"{s['avg_runtime_ms']:.3f}",
                    "N":            s["n_episodes"],
                })

        combined_df = pd.DataFrame(rows)
        print(combined_df.to_string(index=False))
        reporter.save_table(combined_df, "combined_summary.csv")

    print("\n" + "=" * 60)
    print(f"ALL DONE — results in {args.output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()