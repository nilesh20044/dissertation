# gr_benchmark/metrics/reporter.py

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works on all systems
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from gr_benchmark.core.recogniser import RecognitionResult
from .accuracy import compute_accuracy, compute_avg_runtime, compute_spread


class BenchmarkReporter:
    """
    Generates tables and plots from experiment results.
    Produces the figures used in dissertation write-up.
    """

    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Table generation                                                    #
    # ------------------------------------------------------------------ #

    def results_to_dataframe(self, results: list[RecognitionResult]) -> pd.DataFrame:
        """Convert list of RecognitionResult to a tidy pandas DataFrame."""
        return pd.DataFrame([{
            "problem_id":    r.problem_id,
            "recogniser":    r.recogniser,
            "domain":        r.domain,
            "true_goal":     str(r.true_goal),
            "predicted_goal":str(r.predicted_goal),
            "correct":       int(r.correct),
            "runtime_ms":    r.runtime_ms,
            "observability": r.observability,
            "noise_rate":    r.noise_rate,
            "spread":        r.spread(),
        } for r in results])

    def accuracy_table(
        self,
        results: list[RecognitionResult],
        group_by: str = "observability",
    ) -> pd.DataFrame:
        """
        Pivot table: rows = observability/noise level,
                     cols = recogniser,
                     values = accuracy.
        Matches the table format used in Papers 1 and 2.
        """
        df = self.results_to_dataframe(results)
        pivot = df.groupby([group_by, "recogniser"])["correct"].mean().unstack("recogniser")
        pivot.index = [f"{v:.0%}" for v in pivot.index]
        pivot.columns.name = None
        return pivot.round(3)

    def summary_table(self, results: list[RecognitionResult]) -> pd.DataFrame:
        """Overall summary: one row per recogniser."""
        df = self.results_to_dataframe(results)
        summary = df.groupby("recogniser").agg(
            accuracy   = ("correct",    "mean"),
            spread     = ("spread",     "mean"),
            runtime_ms = ("runtime_ms", "mean"),
            n_episodes = ("correct",    "count"),
        ).round(3)
        return summary

    def save_table(self, df: pd.DataFrame, filename: str) -> str:
        """Save DataFrame as CSV."""
        path = os.path.join(self.output_dir, "tables", filename)
        df.to_csv(path)
        print(f"  Saved table: {path}")
        return path

    # ------------------------------------------------------------------ #
    #  Plot generation                                                     #
    # ------------------------------------------------------------------ #

    def plot_early_recognition(
        self,
        results:    list[RecognitionResult],
        title:      str  = "Early Recognition Curve",
        filename:   str  = "early_recognition.png",
        noise_rate: float = 0.0,
    ) -> str:
        """
        Line plot: accuracy vs observability level, one line per recogniser.
        The 'early recognition curve' from Papers 1 and 2.

        Args:
            results:    All results (filtered by noise_rate internally)
            noise_rate: Which noise condition to plot (default: no noise)
        """
        # Filter to chosen noise level
        filtered = [r for r in results if abs(r.noise_rate - noise_rate) < 1e-6]
        if not filtered:
            print(f"  No results for noise_rate={noise_rate}")
            return ""

        df          = self.results_to_dataframe(filtered)
        recognisers = sorted(df["recogniser"].unique())
        obs_levels  = sorted(df["observability"].unique())

        fig, ax = plt.subplots(figsize=(8, 5))
        colors  = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

        for i, rec in enumerate(recognisers):
            rec_df = df[df["recogniser"] == rec]
            accs   = [
                rec_df[rec_df["observability"] == o]["correct"].mean()
                for o in obs_levels
            ]
            ax.plot(
                [f"{o:.0%}" for o in obs_levels],
                accs,
                marker    = "o",
                linewidth = 2,
                markersize= 7,
                label     = rec,
                color     = colors[i % len(colors)],
            )

        ax.set_xlabel("Observability Level", fontsize=12)
        ax.set_ylabel("Accuracy",            fontsize=12)
        ax.set_title(title,                  fontsize=13, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#FAFAFA")
        fig.tight_layout()

        path = os.path.join(self.output_dir, "plots", filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot:  {path}")
        return path

    def plot_noise_robustness(
        self,
        results:      list[RecognitionResult],
        observability: float = 0.5,
        title:        str   = "Noise Robustness",
        filename:     str   = "noise_robustness.png",
    ) -> str:
        """
        Bar chart: accuracy at each noise level, grouped by recogniser.
        """
        filtered = [r for r in results if abs(r.observability - observability) < 1e-6]
        if not filtered:
            print(f"  No results for observability={observability}")
            return ""

        df          = self.results_to_dataframe(filtered)
        recognisers = sorted(df["recogniser"].unique())
        noise_levels= sorted(df["noise_rate"].unique())

        x      = range(len(noise_levels))
        width  = 0.8 / max(len(recognisers), 1)
        colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

        fig, ax = plt.subplots(figsize=(8, 5))

        for i, rec in enumerate(recognisers):
            rec_df = df[df["recogniser"] == rec]
            accs   = [
                rec_df[rec_df["noise_rate"] == n]["correct"].mean()
                for n in noise_levels
            ]
            offset = (i - len(recognisers) / 2 + 0.5) * width
            ax.bar(
                [xi + offset for xi in x],
                accs,
                width = width * 0.9,
                label = rec,
                color = colors[i % len(colors)],
                alpha = 0.85,
            )

        ax.set_xlabel("Noise Rate",  fontsize=12)
        ax.set_ylabel("Accuracy",    fontsize=12)
        ax.set_title(title,          fontsize=13, fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{n:.0%}" for n in noise_levels])
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_facecolor("#FAFAFA")
        fig.tight_layout()

        path = os.path.join(self.output_dir, "plots", filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot:  {path}")
        return path

    def plot_runtime_comparison(
        self,
        results:  list[RecognitionResult],
        title:    str = "Runtime Comparison",
        filename: str = "runtime.png",
    ) -> str:
        """
        Bar chart comparing average runtime per recogniser.
        Highlights the speed advantage of Landmark over GRAQL.
        """
        df      = self.results_to_dataframe(results)
        summary = df.groupby("recogniser")["runtime_ms"].mean().sort_values()

        fig, ax = plt.subplots(figsize=(7, 4))
        bars    = ax.barh(
            summary.index,
            summary.values,
            color=["#2196F3", "#FF5722", "#4CAF50"][:len(summary)],
            alpha=0.85,
        )

        ax.set_xlabel("Average Runtime (ms)", fontsize=12)
        ax.set_title(title,                   fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        ax.set_facecolor("#FAFAFA")

        # Add value labels
        for bar, val in zip(bars, summary.values):
            ax.text(
                val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}ms", va="center", fontsize=10,
            )

        fig.tight_layout()
        path = os.path.join(self.output_dir, "plots", filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot:  {path}")
        return path
    
    
    def plot_online_recognition(
        self,
        curves:   dict[str, dict[int, float]],
        title:    str = "Online Recognition Curve",
        filename: str = "online_recognition.png",
    ) -> str:
        """
            Plot online recognition curves for multiple recognisers.

            Args:
                curves: {recogniser_name: {step: accuracy}}
                        Generated by compute_online_recognition()
        """
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker

        fig, ax = plt.subplots(figsize=(8, 5))
        colors  = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

        for i, (name, curve) in enumerate(curves.items()):
            steps = sorted(curve.keys())
            accs  = [curve[t] for t in steps]
            ax.plot(steps, accs, marker="o", linewidth=2, markersize=6,
                    label=name, color=colors[i % len(colors)])

        ax.set_xlabel("Observations Seen (t)", fontsize=12)
        ax.set_ylabel("Accuracy",              fontsize=12)
        ax.set_title(title,                    fontsize=13, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#FAFAFA")
        fig.tight_layout()

        path = os.path.join(self.output_dir, "plots", filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot:  {path}")
        return path