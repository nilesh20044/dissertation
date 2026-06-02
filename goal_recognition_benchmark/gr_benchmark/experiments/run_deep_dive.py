#!/usr/bin/env python
# experiments/run_deep_dive.py
"""
Deep-dive experiment: all recognisers on one domain.

Produces:
  results/tables/raw_results.csv          — every recognition event
  results/tables/accuracy_by_obs.csv      — accuracy × observability pivot
  results/tables/accuracy_by_noise.csv    — accuracy × noise pivot
  results/tables/summary.csv             — per-recogniser summary
  results/tables/fscore.csv              — precision / recall / F-score
  results/plots/early_recognition.png    — accuracy vs obs level
  results/plots/noise_robustness.png     — accuracy vs noise rate
  results/plots/runtime.png              — runtime comparison
  results/plots/fscore.png               — F-score comparison

Usage:
  python experiments/run_deep_dive.py --domain Hanoi
  python experiments/run_deep_dive.py --domain FourRooms --episodes 2000
  python experiments/run_deep_dive.py --domain GridOpen  --n-problems 30

All output written to:  results/<domain>/
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import json

# ── allow running from project root ──────────────────────────────────────────
# path: project_root/gr_benchmark/experiments/run_deep_dive.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ── Robust train helper (handles any signature variant) ─────────────────────

def _train(rec, domain: str, goal_set: list, env):
    try:
        rec.train(domain, goal_set, env)
    except TypeError:
        try:
            rec.train(goal_set)
        except TypeError:
            pass

# ── Paper-accurate settings ───────────────────────────────────────────────────
OBS_LEVELS  = [0.1, 0.3, 0.5, 0.7, 1.0]
NOISE_RATES = [0.0, 0.1, 0.15]


# ── Domain registry ───────────────────────────────────────────────────────────

def build_env_and_goals(domain: str):
    from gr_benchmark.environments import (
        make_open_grid, make_maze_grid, make_3block_world,
        make_four_rooms, make_hanoi, make_frozen_lake, make_taxi,
        make_four_rooms_goals, make_hanoi_goals,
        make_frozen_lake_goals, make_taxi_goals,
        make_standard_goals_3block, ObservationGenerator,
    )

    dispatch = {
        "GridOpen":    (make_open_grid,    lambda e: ((0,0),(4,4),[(4,4),(0,4),(4,0),(2,2)])),
        "GridMaze":    (make_maze_grid,    lambda e: ((0,0),(4,4),[(4,4),(0,4),(4,0),(2,2)])),
        "BlocksWorld": (make_3block_world, lambda e: make_standard_goals_3block()),
        "FourRooms":   (make_four_rooms,   lambda e: make_four_rooms_goals(e)),
        "Hanoi":       (make_hanoi,        lambda e: make_hanoi_goals(e)),
        "FrozenLake":  (make_frozen_lake,  lambda e: make_frozen_lake_goals(e)),
        "Taxi":        (make_taxi,         lambda e: make_taxi_goals()),
    }
    if domain not in dispatch:
        print(f"Unknown domain '{domain}'. Available: {list(dispatch.keys())}")
        sys.exit(1)

    factory, goals_fn = dispatch[domain]
    env   = factory()
    start, true_goal, goal_set = goals_fn(env)
    return env, start, true_goal, goal_set


def build_recognisers(env, episodes: int):
    from gr_benchmark.recognisers import GRAQLRecogniser, LandmarkRecogniser
    from gr_benchmark.recognisers.random_baseline import RandomRecogniser
    from gr_benchmark.core.environment import PlanningEnvironment

    recs = [
        GRAQLRecogniser(env, measure="maxutil",  n_episodes=episodes),
        GRAQLRecogniser(env, measure="kl",       n_episodes=episodes),
        GRAQLRecogniser(env, measure="divpoint", n_episodes=episodes),
        GRAQLRecogniser(env, measure="draco",    n_episodes=episodes),
        RandomRecogniser(),
    ]

    # Landmark only works on Tier 2 (PlanningEnvironment)
    if isinstance(env, PlanningEnvironment):
        recs.insert(4, LandmarkRecogniser(env, mode="hgc"))
        recs.insert(5, LandmarkRecogniser(env, mode="huniq"))

    return recs


# ── Main experiment ───────────────────────────────────────────────────────────

def run(domain: str, episodes: int, n_problems: int, seed: int,
        output_dir: str, verbose: bool = True) -> dict:

    t_total = time.time()

    def log(msg: str):
        if verbose:
            print(msg, flush=True)

    log(f"\n{'='*60}")
    log(f"  Deep-Dive Experiment: {domain}")
    log(f"  Episodes: {episodes}  |  Problems/condition: {n_problems}  |  Seed: {seed}")
    log(f"{'='*60}\n")

    # ── Build environment ──────────────────────────────────────────────
    log(f"Building {domain}...")
    env, start, true_goal, goal_set = build_env_and_goals(domain)
    log(f"  {len(env.get_all_states())} states  |  {env.action_space.n} actions  |  {len(goal_set)} goals")
    log(f"  Start: {start}  |  True goal: {true_goal}")
    log(f"  Goal set: {goal_set}\n")

    # ── Build recognisers ──────────────────────────────────────────────
    log("Building recognisers...")
    recs = build_recognisers(env, episodes)
    log(f"  {[r.name for r in recs]}\n")

    # ── Train all recognisers ──────────────────────────────────────────
    log("Training phase...")
    t_train = time.time()
    for rec in recs:
        _train(rec, domain, goal_set, env)
    log(f"  Training complete in {time.time()-t_train:.1f}s\n")

    # ── Run recognition episodes ───────────────────────────────────────
    from gr_benchmark.environments import ObservationGenerator

    all_results = []
    total_runs   = len(OBS_LEVELS) * len(NOISE_RATES) * n_problems * len(recs)
    done         = 0
    t_recog      = time.time()

    log("Recognition phase...")
    for obs in OBS_LEVELS:
        for noise in NOISE_RATES:
            for ep in range(n_problems):
                gen   = ObservationGenerator(env, seed=seed + ep)
                prob  = gen.generate(
                    start, true_goal, goal_set,
                    observability=obs,
                    noise_rate=noise,
                    episode_id=ep,
                )
                for rec in recs:
                    result = rec.recognise(prob)
                    all_results.append(result)
                    done += 1

            if verbose:
                pct = done / total_runs * 100
                bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                print(f"\r  [{bar}] {pct:.0f}%  obs={obs:.0%} noise={noise:.0%}", end="", flush=True)

    log(f"\n  Recognition complete in {time.time()-t_recog:.1f}s\n")

    # ── Compute metrics ────────────────────────────────────────────────
    from gr_benchmark.metrics import BenchmarkReporter
    from gr_benchmark.metrics.accuracy import (
        compute_summary_table, compute_precision_recall_fscore,
    )

    domain_output = os.path.join(output_dir, domain)
    reporter      = BenchmarkReporter(output_dir=domain_output)

    log("Computing metrics and saving results...")

    # 1. Raw results CSV
    df_raw = reporter.results_to_dataframe(all_results)
    reporter.save_table(df_raw, "raw_results.csv")

    # 2. Accuracy by observability (paper Table 2 format)
    df_obs = reporter.accuracy_table(all_results, group_by="observability")
    reporter.save_table(df_obs, "accuracy_by_obs.csv")
    log("\n  Accuracy by observability level:")
    log("  " + df_obs.to_string().replace("\n", "\n  "))

    # 3. Accuracy by noise rate
    df_noise = reporter.accuracy_table(all_results, group_by="noise_rate")
    reporter.save_table(df_noise, "accuracy_by_noise.csv")

    # 4. Summary table
    df_sum = reporter.summary_table(all_results)
    reporter.save_table(df_sum, "summary.csv")
    log("\n  Overall summary:")
    log("  " + df_sum.to_string().replace("\n", "\n  "))

    # 5. Precision / Recall / F-score
    prf = compute_precision_recall_fscore(all_results)
    import pandas as pd
    df_prf = pd.DataFrame(prf).T.round(3)
    reporter.save_table(df_prf, "fscore.csv")
    log("\n  Precision / Recall / F-score:")
    log("  " + df_prf.to_string().replace("\n", "\n  "))

    # ── Plots ──────────────────────────────────────────────────────────
    log("\nGenerating plots...")

    reporter.plot_early_recognition(
        all_results,
        title    = f"Early Recognition — {domain} (no noise)",
        filename = "early_recognition.png",
        noise_rate = 0.0,
    )
    reporter.plot_early_recognition(
        all_results,
        title    = f"Early Recognition — {domain} (10% noise)",
        filename = "early_recognition_noise.png",
        noise_rate = 0.1,
    )
    reporter.plot_noise_robustness(
        all_results,
        observability = 1.0,
        title    = f"Noise Robustness — {domain} (full obs)",
        filename = "noise_robustness.png",
    )
    reporter.plot_runtime_comparison(
        all_results,
        title    = f"Runtime Comparison — {domain}",
        filename = "runtime.png",
    )
    _plot_fscore(df_prf, domain_output, domain)

    # ── Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - t_total
    log(f"\n{'='*60}")
    log(f"  Done in {elapsed:.1f}s")
    log(f"  Results saved to: {os.path.abspath(domain_output)}/")
    log(f"{'='*60}\n")

    # Return structured summary for dashboard consumption
    recognisers = sorted(set(r.recogniser for r in all_results))
    summaries = []
    for name in recognisers:
        subset = [r for r in all_results if r.recogniser == name]
        s      = compute_summary_table(subset)
        by_obs = {}
        for obs in OBS_LEVELS:
            sub = [r for r in subset if abs(r.observability - obs) < 1e-6
                   and r.noise_rate == 0.0]
            by_obs[str(obs)] = round(sum(r.correct for r in sub) / max(len(sub), 1), 4)
        summaries.append({
            "recogniser": name,
            "accuracy":   round(s["accuracy"],       4),
            "spread":     round(s["spread"],          3),
            "runtime_ms": round(s["avg_runtime_ms"],  3),
            "n_episodes": s["n_episodes"],
            "by_obs":     by_obs,
            "fscore":     round(prf.get(name, {}).get("fscore", 0), 3),
            "precision":  round(prf.get(name, {}).get("precision", 0), 3),
            "recall":     round(prf.get(name, {}).get("recall", 0), 3),
        })

    return {
        "domain":     domain,
        "elapsed_s":  round(elapsed, 2),
        "n_goals":    len(goal_set),
        "episodes":   episodes,
        "summaries":  summaries,
        "output_dir": os.path.abspath(domain_output),
        "plots": {
            "early_recognition":       os.path.join(domain_output, "plots", "early_recognition.png"),
            "early_recognition_noise": os.path.join(domain_output, "plots", "early_recognition_noise.png"),
            "noise_robustness":        os.path.join(domain_output, "plots", "noise_robustness.png"),
            "runtime":                 os.path.join(domain_output, "plots", "runtime.png"),
            "fscore":                  os.path.join(domain_output, "plots", "fscore.png"),
        },
    }


def _plot_fscore(df_prf, output_dir: str, domain: str):
    """F-score bar chart — clean comparison across recognisers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "fscore" not in df_prf.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#00BCD4", "#795548"]
    names   = list(df_prf.index)
    fscores = list(df_prf["fscore"])

    bars = ax.bar(names, fscores,
                  color=[colors[i % len(colors)] for i in range(len(names))],
                  alpha=0.85, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, fscores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("F-score", fontsize=12)
    ax.set_title(f"F-score Comparison — {domain}", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.tick_params(axis="x", rotation=15, labelsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(output_dir, "plots", "fscore.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot:  {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deep-dive experiment: all recognisers on one domain",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/run_deep_dive.py --domain Hanoi
  python experiments/run_deep_dive.py --domain FourRooms --episodes 2000 --n-problems 30
  python experiments/run_deep_dive.py --domain GridOpen  --output my_results/
        """
    )
    parser.add_argument("--domain",     default="Hanoi",
                        help="Domain name (default: Hanoi)")
    parser.add_argument("--episodes",   type=int, default=1000,
                        help="Q-learning episodes per goal (default: 1000)")
    parser.add_argument("--n-problems", type=int, default=20, dest="n_problems",
                        help="Problems per (obs, noise) condition (default: 20)")
    parser.add_argument("--seed",       type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output",     default="results",
                        help="Output directory (default: results/)")

    args = parser.parse_args()
    run(
        domain     = args.domain,
        episodes   = args.episodes,
        n_problems = args.n_problems,
        seed       = args.seed,
        output_dir = args.output,
    )