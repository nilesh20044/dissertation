#!/usr/bin/env python
# hpc/combine_seeds.py
# Run after array job completes to combine results across seeds.
# Usage: python hpc/combine_seeds.py --results_dir results_hpc

import argparse
import os
import glob
import pandas as pd

from gr_benchmark.metrics import BenchmarkReporter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results_hpc")
    args = parser.parse_args()

    # Find all per-seed summary CSVs
    pattern  = os.path.join(args.results_dir, "seed_*", "tables", "combined_summary.csv")
    csv_files = sorted(glob.glob(pattern))

    if not csv_files:
        print(f"No seed results found in {args.results_dir}/seed_*/")
        return

    print(f"Found {len(csv_files)} seed results")
    dfs = [pd.read_csv(f) for f in csv_files]
    combined = pd.concat(dfs, ignore_index=True)

    # Aggregate: mean accuracy and runtime across seeds
    combined["Accuracy_float"] = combined["Accuracy"].str.rstrip("%").astype(float)
    combined["Runtime_float"]  = combined["Runtime (ms)"].astype(float)

    summary = combined.groupby(["Domain", "Recogniser"]).agg(
        Accuracy_mean = ("Accuracy_float", "mean"),
        Accuracy_std  = ("Accuracy_float", "std"),
        Runtime_mean  = ("Runtime_float",  "mean"),
        N_seeds       = ("Accuracy_float", "count"),
    ).round(2)

    summary["Accuracy"] = summary.apply(
        lambda r: f"{r['Accuracy_mean']:.1f}% ±{r['Accuracy_std']:.1f}%", axis=1
    )

    print("\nCombined results across all seeds:")
    print(summary[["Accuracy", "Runtime_mean", "N_seeds"]].to_string())

    out_path = os.path.join(args.results_dir, "combined_all_seeds.csv")
    summary.to_csv(out_path)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()