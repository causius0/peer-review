#!/usr/bin/env python3
"""Figures for the paper, built from rescore.py's output. Sends no API calls.

Run rescore.py first; this script reads outputs/rescore_summary[_test].csv and
the per-paper review CSVs of the same complete runs, so the figures always
match the tables.

  fig1_vs_human        central comparison: each model vs. a single human
                       reviewer on the identical leave-one-out target
  fig2_rating_shift    distribution of the model's mean rating vs. the human
                       mean rating (leniency / severity)
  fig3_calibration     model mean rating as a function of the human mean rating

Each figure is written as a vector PDF (for LaTeX) and a 300-dpi PNG.

Usage:
  python make_figures.py                 # train split
  python make_figures.py --split test
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import rescore

ROOT = Path(__file__).parent
FONT_DIR = ROOT / "figures" / "fonts"

# --------------------------------------------------------------------------- #
# Style. One ink for models, one accent for the human reference, warm greys
# for context. The model/human pair passes the colour-vision-deficiency checks
# (protan dE 19.5, normal dE 25.3, both >= 3:1 contrast on white).
# --------------------------------------------------------------------------- #
INK = "#3a6ea5"  # models
HUMAN = "#c4702e"  # single human reviewer
HUMAN_BAND = "#f1dcc8"
CONTEXT = "#cfc8bc"  # human distribution, ghost lines
GHOST = "#e2ddd4"
TEXT = "#2a2826"
MUTED = "#6f6a62"
GRID = "#ece8e1"
TITLE_FONT = "Fira Sans Medium"


def set_style() -> None:
    for ttf in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update(
        {
            "font.family": "Fira Sans",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": TEXT,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 4,
            "text.color": TEXT,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,  # embed TrueType, keep text selectable
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.unicode_minus": True,
        }
    )


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out_dir / f"{name}.pdf")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load(split: str):
    suffix = "_test" if split == "test" else ""
    summary = pd.read_csv(ROOT / "outputs" / f"rescore_summary{suffix}.csv")
    human = summary[summary["model"] == rescore.HUMAN_ROW].iloc[0]
    models = summary[summary["model"] != rescore.HUMAN_ROW].sort_values("rho_loo", ascending=False)
    paths = rescore.find_review_csvs(ROOT, split)
    per_paper = {slug: rescore.load_run(paths[slug]) for slug in models["model"]}
    return human, models.reset_index(drop=True), per_paper


# --------------------------------------------------------------------------- #
# Figure 1: model vs. single human reviewer
# --------------------------------------------------------------------------- #
def fig_vs_human(human, models, out_dir: Path) -> None:
    n = len(models)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 0.36 * n + 1.15), sharey=True)
    panels = [
        ("kappa_loo", "Accept/reject agreement (Cohen’s κ)"),
        ("rho_loo", "Rating agreement (Spearman ρ)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        lo, hi = human[f"{key}_lo"], human[f"{key}_hi"]
        ax.axvspan(lo, hi, color=HUMAN_BAND, lw=0, zorder=0)
        ax.axvline(human[key], color=HUMAN, lw=1.4, zorder=1)
        ax.hlines(y, models[f"{key}_lo"], models[f"{key}_hi"], color=INK, lw=1.6, zorder=2)
        ax.scatter(models[key], y, s=34, color=INK, edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_title(title, loc="left", fontfamily=TITLE_FONT, fontweight=500, pad=16)
        ax.grid(axis="y", visible=False)
        lo_all = min(models[f"{key}_lo"].min(), lo)
        hi_all = max(models[f"{key}_hi"].max(), hi)
        pad = 0.08 * (hi_all - lo_all)
        ax.set_xlim(max(0, lo_all - pad), hi_all + pad)
        ax.set_ylim(-0.7, n - 0.3)
        ax.text(
            human[key], n - 0.3, "single human reviewer",
            color=HUMAN, fontsize=7.5, ha="center", va="bottom", clip_on=False,
        )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models["display"])
    fig.tight_layout(w_pad=2.0)
    save(fig, out_dir, "fig1_vs_human")


# --------------------------------------------------------------------------- #
# Figure 2: rating distributions
# --------------------------------------------------------------------------- #
def grid_for(n: int, width: float = 6.75, row_h: float = 1.7):
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width, row_h * rows + 0.35), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def label_bottom_edge(axes, xlabel: str) -> None:
    """X tick labels and label on every panel with no visible panel below it."""
    rows, cols = axes.shape
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            below = axes[r + 1, c] if r + 1 < rows else None
            if ax.get_visible() and (below is None or not below.get_visible()):
                ax.tick_params(axis="x", labelbottom=True)
                ax.set_xlabel(xlabel)


def fig_rating_shift(models, per_paper, out_dir: Path) -> None:
    bins = np.arange(1, 10.01, 0.5)
    fig, axes = grid_for(len(models))
    for ax, (_, m) in zip(axes.flat, models.iterrows()):
        df = per_paper[m["model"]]
        h = df["human_rates"].apply(np.mean)
        a = df["ai_rates"].apply(np.mean)
        ax.hist(h, bins=bins, color=CONTEXT, rwidth=0.86, density=True, label="human (mean of 4)")
        ax.hist(a, bins=bins, histtype="step", color=INK, lw=1.6, density=True, label="model (mean of 4)")
        ax.axvline(rescore.ACCEPT_THRESHOLD, color=MUTED, lw=0.7)
        ax.set_title(m["display"], loc="left", fontfamily=TITLE_FONT, fontweight=500, pad=14)
        ax.text(
            0, 1.03, f"shift {m['leniency']:+.2f} · accepts {100 * m['accept_rate_ai']:.0f}%",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=MUTED,
        )
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_xticks([2, 4, 6, 8, 10])
    label_bottom_edge(axes, "Mean rating (1–10)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, out_dir, "fig2_rating_shift")


# --------------------------------------------------------------------------- #
# Figure 3: calibration of the model rating against the human rating
# --------------------------------------------------------------------------- #
def binned(df: pd.DataFrame, edges: np.ndarray):
    h = df["human_rates"].apply(np.mean).to_numpy()
    a = df["ai_rates"].apply(np.mean).to_numpy()
    which = np.digitize(h, edges) - 1
    xs, ys, es = [], [], []
    for b in range(len(edges) - 1):
        sel = which == b
        if sel.sum() < 15:
            continue
        xs.append(h[sel].mean())
        ys.append(a[sel].mean())
        es.append(1.96 * a[sel].std(ddof=1) / np.sqrt(sel.sum()))
    return np.array(xs), np.array(ys), np.array(es)


def fig_calibration(models, per_paper, out_dir: Path) -> None:
    edges = np.arange(1.5, 9.01, 0.75)
    curves = {m: binned(per_paper[m], edges) for m in models["model"]}
    fig, axes = grid_for(len(models), row_h=1.95)
    for ax, (_, m) in zip(axes.flat, models.iterrows()):
        ax.plot([1, 10], [1, 10], color=CONTEXT, lw=0.9, zorder=0)
        for other, (xs, ys, _) in curves.items():
            if other != m["model"]:
                ax.plot(xs, ys, color=GHOST, lw=1.0, zorder=1)
        xs, ys, es = curves[m["model"]]
        ax.fill_between(xs, ys - es, ys + es, color=INK, alpha=0.16, lw=0, zorder=2)
        ax.plot(xs, ys, color=INK, lw=1.8, zorder=3)
        ax.scatter(xs, ys, s=12, color=INK, edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_title(m["display"], loc="left", fontfamily=TITLE_FONT, fontweight=500)
        ax.set_xlim(1.5, 9)
        ax.set_ylim(1.5, 9)
        ax.set_xticks([2, 4, 6, 8])
        ax.set_yticks([2, 4, 6, 8])
        ax.set_aspect("equal")
    label_bottom_edge(axes, "Human mean rating")
    for ax in axes[:, 0]:
        ax.set_ylabel("Model mean rating")
        ax.tick_params(axis="y", labelcolor=MUTED)
    for ax in axes.flat:
        ax.tick_params(axis="y", labelcolor=MUTED)
    fig.tight_layout()
    save(fig, out_dir, "fig3_calibration")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    out_dir = args.out_dir / ("test" if args.split == "test" else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_style()
    human, models, per_paper = load(args.split)
    fig_vs_human(human, models, out_dir)
    fig_rating_shift(models, per_paper, out_dir)
    fig_calibration(models, per_paper, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
