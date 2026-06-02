# gr_benchmark/plotting/plots.py
"""
Experiment result plots — Pereira et al. 2020 / Amado et al. 2022 style.

Plots generated:
  accuracy_vs_obs     — line chart, one line per method
  f1_vs_obs           — same for F1-score
  spread_vs_obs       — bar chart
  runtime_comparison  — horizontal bar chart
  method_heatmap      — domain × method accuracy heatmap
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional

# ── Style ────────────────────────────────────────────────────────────────────
STYLE = {
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#161b27",
    "axes.edgecolor":    "#2e3547",
    "axes.labelcolor":   "#c9d1d9",
    "axes.titlecolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#c9d1d9",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.8,
    "grid.alpha":        0.6,
    "legend.facecolor":  "#161b27",
    "legend.edgecolor":  "#2e3547",
    "font.family":       "monospace",
}

METHOD_COLORS = {
    "Landmark-hgc":    "#58a6ff",
    "Landmark-huniq":  "#3fb950",
    "Landmark-filter": "#bc8cff",
    "GRAQL-maxutil":   "#ff7b72",
    "GRAQL-kl":        "#ffa657",
    "GRAQL-dp":        "#d2a8ff",
    "Random":          "#6e7681",
    "JAR-hgc":         "#79c0ff",
    "JAR-huniq":       "#56d364",
    "Paper":           "#f0f0f0",   # reference line
}

METHOD_MARKERS = {
    "Landmark-hgc":    "o",
    "Landmark-huniq":  "s",
    "Landmark-filter": "^",
    "GRAQL-maxutil":   "D",
    "GRAQL-kl":        "P",
    "GRAQL-dp":        "X",
    "Random":          ".",
    "JAR-hgc":         "o",
    "JAR-huniq":       "s",
}


def _apply_style():
    plt.rcParams.update(STYLE)


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#8b949e")


def _marker(method: str) -> str:
    return METHOD_MARKERS.get(method, "o")


def _savefig(fig, path: str, formats: List[str]):
    for fmt in formats:
        out = Path(path).with_suffix(f".{fmt}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out), bbox_inches="tight", dpi=150)
    plt.close(fig)


# ── Main plot functions ───────────────────────────────────────────────────────

def accuracy_vs_obs(
    df: pd.DataFrame,
    domain: str,
    out_path: str,
    formats: List[str] = ("png",),
    metric: str = "accuracy",
    title: Optional[str] = None,
    paper_values: Optional[dict] = None,   # {obs_level: value} reference line
):
    """
    Line chart: metric vs observability level, one line per method.

    df columns expected: method, obs_level, accuracy, f1, spread
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    methods = df["method"].unique()
    obs_levels = sorted(df["obs_level"].unique())

    for method in sorted(methods):
        sub = df[df["method"] == method].sort_values("obs_level")
        vals = sub.groupby("obs_level")[metric].mean()
        ax.plot(
            vals.index, vals.values,
            label=method,
            color=_color(method),
            marker=_marker(method),
            linewidth=2.0,
            markersize=6,
        )

    # Optional paper reference line
    if paper_values:
        xs = sorted(paper_values.keys())
        ys = [paper_values[x] for x in xs]
        ax.plot(xs, ys, label="Paper (published)",
                color=_color("Paper"), linestyle="--",
                linewidth=1.5, marker="*", markersize=7)

    ax.set_xlabel("Observability (%)", fontsize=11)
    ax.set_ylabel(metric.capitalize(), fontsize=11)
    ax.set_title(title or f"{domain} — {metric.capitalize()} vs Observability", fontsize=13)
    ax.set_xticks(obs_levels)
    ax.set_xticklabels([f"{o}%" for o in obs_levels])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(True, axis="y")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    _savefig(fig, out_path, formats)


def spread_vs_obs(
    df: pd.DataFrame,
    domain: str,
    out_path: str,
    formats: List[str] = ("png",),
):
    """Bar chart: average spread per method per obs level."""
    _apply_style()
    methods    = sorted(df["method"].unique())
    obs_levels = sorted(df["obs_level"].unique())

    n_methods = len(methods)
    bar_w     = 0.8 / n_methods
    fig, ax   = plt.subplots(figsize=(9, 5))

    for i, method in enumerate(methods):
        sub  = df[df["method"] == method]
        vals = [sub[sub["obs_level"] == o]["spread"].mean() for o in obs_levels]
        xs   = np.arange(len(obs_levels)) + i * bar_w - 0.4 + bar_w / 2
        ax.bar(xs, vals, width=bar_w * 0.9, label=method,
               color=_color(method), alpha=0.85)

    ax.set_xticks(np.arange(len(obs_levels)))
    ax.set_xticklabels([f"{o}%" for o in obs_levels])
    ax.set_xlabel("Observability (%)", fontsize=11)
    ax.set_ylabel("Average Spread", fontsize=11)
    ax.set_title(f"{domain} — Spread vs Observability", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y")
    fig.tight_layout()
    _savefig(fig, out_path, formats)


def runtime_comparison(
    df: pd.DataFrame,
    domain: str,
    out_path: str,
    formats: List[str] = ("png",),
):
    """Horizontal bar chart: median runtime per method."""
    _apply_style()
    methods = sorted(df["method"].unique())
    rts     = [df[df["method"] == m]["runtime_ms"].median() for m in methods]

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(methods) + 2))
    bars = ax.barh(methods, rts, color=[_color(m) for m in methods], alpha=0.85)

    for bar, rt in zip(bars, rts):
        ax.text(bar.get_width() + max(rts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{rt:.1f}ms", va="center", fontsize=9)

    ax.set_xlabel("Median Runtime (ms)", fontsize=11)
    ax.set_title(f"{domain} — Recognition Runtime", fontsize=13)
    ax.grid(True, axis="x")
    fig.tight_layout()
    _savefig(fig, out_path, formats)


def method_heatmap(
    df: pd.DataFrame,
    out_path: str,
    formats: List[str] = ("png",),
    metric: str = "accuracy",
):
    """
    Heatmap: domains (rows) × methods (cols), cell = mean accuracy.
    Useful for multi-domain comparison tables.
    """
    _apply_style()
    pivot = df.groupby(["domain", "method"])[metric].mean().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.4),
                                    max(4, len(pivot.index) * 0.8)))

    im = ax.imshow(pivot.values, aspect="auto",
                   cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label=metric.capitalize())

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if val < 0.5 else "black")

    ax.set_title(f"Method Comparison — {metric.capitalize()}", fontsize=13)
    fig.tight_layout()
    _savefig(fig, out_path, formats)


def extractor_comparison(
    df: pd.DataFrame,
    domain: str,
    out_path: str,
    formats: List[str] = ("png",),
    metric: str = "accuracy",
):
    """
    Side-by-side comparison of BFS vs RPG vs JAR extractors.
    One group per obs level, bars per extractor.
    """
    _apply_style()
    extractor_colors = {"BFS": "#58a6ff", "RPG": "#3fb950", "JAR": "#ffa657"}

    extractors = sorted(df["extractor"].unique()) if "extractor" in df.columns else []
    if not extractors:
        return

    obs_levels = sorted(df["obs_level"].unique())
    n_ext  = len(extractors)
    bar_w  = 0.8 / n_ext
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, ext in enumerate(extractors):
        sub  = df[df["extractor"] == ext]
        vals = [sub[sub["obs_level"] == o][metric].mean() for o in obs_levels]
        xs   = np.arange(len(obs_levels)) + i * bar_w - 0.4 + bar_w / 2
        ax.bar(xs, vals, width=bar_w * 0.9, label=ext,
               color=extractor_colors.get(ext, "#8b949e"), alpha=0.85)

    ax.set_xticks(np.arange(len(obs_levels)))
    ax.set_xticklabels([f"{o}%" for o in obs_levels])
    ax.set_xlabel("Observability (%)", fontsize=11)
    ax.set_ylabel(metric.capitalize(), fontsize=11)
    ax.set_title(f"{domain} — BFS vs RPG vs JAR Extractor", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y")
    fig.tight_layout()
    _savefig(fig, out_path, formats)


def generate_all(
    df: pd.DataFrame,
    out_dir: str,
    domain: str,
    formats: List[str] = ("png",),
    paper_ref: Optional[dict] = None,
):
    """Generate all standard plots for a set of results."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    accuracy_vs_obs(df, domain,
                    str(out / f"{domain}_accuracy"),
                    formats=formats, metric="accuracy",
                    paper_values=paper_ref)
    accuracy_vs_obs(df, domain,
                    str(out / f"{domain}_f1"),
                    formats=formats, metric="f1")
    spread_vs_obs(df, domain,
                  str(out / f"{domain}_spread"),
                  formats=formats)
    runtime_comparison(df, domain,
                       str(out / f"{domain}_runtime"),
                       formats=formats)
    if "extractor" in df.columns and df["extractor"].nunique() > 1:
        extractor_comparison(df, domain,
                             str(out / f"{domain}_extractors"),
                             formats=formats)

    print(f"  Plots saved to {out}/")