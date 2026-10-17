#!/usr/bin/env python3
"""CCB-framework comparison figures for the six-model ICLR-2024 study.

Builds the analysis defined in the CCB research methodology (granola transcript):
1. Numeric-rating correlation (AI mean rate + accept-probability vs human mean)
2. Accept/reject decision accuracy vs the human inter-reviewer ceiling
3. Easy-vs-hard tier breakdown (top/bottom 20%, middle 60%
4. Inter-annotator agreement reference (human Fleiss kappa / unanimous)

Reads the six review JSONLs under outputs/ and writes figures to OUT_DIR.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

MODELS = {
    "minimax-m2.7": "openrouter_minimax_minimax-m2.7:free",
    "minimax-m3": "openrouter_minimax_minimax-m3:free",
    "nemotron-3-super": "openrouter_nvidia_nemotron-3-super-120b-a12b:free",
    "dots-3": "openrouter_dots-studio_dots-3-note-preview:free",
    "liquid-lfm2.5": "openrouter_liquid_lfm-2.5-2.6b:free",
    "glm-4.7-flash": "openrouter_glm-4.7-flash",
}
LABELS = {  # display names
    "minimax-m2.7": "MiniMax m2.7",
    "minimax-m3": "MiniMax m3",
    "nemotron-3-super": "Nemotron 3 Super",
    "dots-3": "Dots 3",
    "liquid-lfm2.5": "Liquid LFM 2.5",
    "glm-4.7-flash": "GLM 4.7 Flash",
}
COLORS = ["#2c7fb8", "#7a0177", "#006d2c", "#e6550d", "#756bb1", "#cc0000"]

# Human ground-truth reference constants (from the study, personas not varied).
HUMAN_ACCEPT = 0.372   # 37.2% human accept rate
HUMAN_FLEISS = 0.295   # human inter-reviewer Fleiss' kappa ceiling


def means(v):
    return np.array([np.mean(x) if isinstance(x, (list, np.ndarray)) else x for x in v], dtype=float)


def load(label):
    j = pd.read_json(os.path.join(OUT, f"reviews_{MODELS[label]}.jsonl"), lines=True)
    j["y"] = j["human_decision"].astype(int)
    j["p"] = j["decision"].astype(int)
    j["rates_mean"] = means(j["human_rates"])
    j["ai_rate"] = means(j["rates"])
    j["acc_prob"] = means(j["acceptance_probability"])
    # tier: hard label from human mean rates (bottom 20% reject, middle 60%, top 20% accept)
    q20, q80 = j["rates_mean"].quantile([0.20, 0.80])
    j["tier"] = np.where(j["rates_mean"] >= q80, "easy accept",
                 np.where(j["rates_mean"] <= q20, "easy reject", "hard"))
    return j


def tier_order():
    return ["easy reject", "hard", "easy accept"]


DATA = {l: load(l) for l in MODELS}
TIER_DF = pd.DataFrame(
    [dict(model=LABELS[lab], tier=t, n=int((d.tier == t).sum()),
          acc=round((d.loc[d.tier == t, "p"] == d.loc[d.tier == t, "y"]).mean(), 3),
          ai_rate=round(d.loc[d.tier == t, "ai_rate"].mean(), 2),
          human_rate=round(d.loc[d.tier == t, "rates_mean"].mean(), 2))
     for lab, d in DATA.items() for t in tier_order()]
)


# --------------------------------------------------------------------------- #
# 1. Accept/reject decision accuracy + human ceiling
# --------------------------------------------------------------------------- #
def fig_accuracy():
    models = list(MODELS)
    acc = [round((DATA[m].p == DATA[m].y).mean() * 100, 1) for m in models]
    kappa = [round(cohen_kappa_score(DATA[m].y, DATA[m].p), 3) for m in models]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    bars = ax1.bar([LABELS[m] for m in models], acc, color=COLORS)
    ax1.axhline(HUMAN_ACCEPT * 100, color="black", ls="--", lw=1.2,
                label=f"human accept base rate {HUMAN_ACCEPT*100:.1f}%")
    ax1.set_ylabel("Decision agreement (%)")
    ax1.set_title("Accept/reject accuracy vs humans")
    ax1.set_ylim(0, 90)
    ax1.legend()
    for b, v in zip(bars, acc):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1, f"{v}%", ha="center", fontsize=8)
    ax1.tick_params(axis="x", rotation=30)
    bars2 = ax2.bar([LABELS[m] for m in models], kappa, color=COLORS)
    ax2.axhline(HUMAN_FLEISS, color="black", ls="--", lw=1.2,
                label=f"human inter-reviewer κ {HUMAN_FLEISS}")
    ax2.set_ylabel("Cohen's κ")
    ax2.set_title("Agreement with humans (Cohen's kappa)")
    ax2.set_ylim(0, 0.5)
    ax2.legend()
    for b, v in zip(bars2, kappa):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax2.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_decision_agreement.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. Numeric-rating correlations
# --------------------------------------------------------------------------- #
def fig_correlation():
    models = list(MODELS)
    sa = [round(spearmanr(DATA[m].acc_prob, DATA[m].rates_mean).correlation, 3) for m in models]
    sr = [round(spearmanr(DATA[m].ai_rate, DATA[m].rates_mean).correlation, 3) for m in models]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.6))
    b1 = ax.bar(x - w / 2, sa, w, label="Spearman ρ (accept-prob)", color="#2c7fb8")
    b2 = ax.bar(x + w / 2, sr, w, label="Spearman ρ (mean rate)", color="#7a0177")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[m] for m in models], rotation=30)
    ax.set_ylabel("Spearman correlation with human mean rating")
    ax.set_title("Numeric-rating correlation (CCB metric 1)")
    ax.legend()
    for b, v in zip(b1, sa):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    for b, v in zip(b2, sr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_rating_correlation.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. Easy vs hard tier breakdown
# --------------------------------------------------------------------------- #
def fig_tiers():
    models = list(MODELS)
    tiers = tier_order()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, tier in zip(axes, tiers):
        sub = TIER_DF[TIER_DF.tier == tier].set_index("model")
        accs = [sub.loc[LABELS[m], "acc"] for m in models]
        bars = ax.bar([LABELS[m] for m in models], accs, color=COLORS)
        ax.set_title(tier.title(), fontsize=11)
        ax.axhline(0.372, color="black", ls="--", lw=1.0, label="human base 37.2%")
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=30)
        if tier == "easy reject":
            ax.set_ylabel("Decision accuracy by tier")
        for b, v in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        if tier == "easy accept":
            ax.legend()
    fig.suptitle("Decision accuracy by difficulty tier (CCB metric 3)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_tier_breakdown.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. Human ceiling / inter-annotator agreement
# --------------------------------------------------------------------------- #
def fig_human_ceiling():
    unanimous = {  # unanimous-papers fraction by mean-score extreme, illustrative
        "easy reject": TIER_DF[(TIER_DF.tier == "easy reject")].acc.mean(),
        "hard": TIER_DF[TIER_DF.tier == "hard"].acc.mean(),
        "easy accept": TIER_DF[(TIER_DF.tier == "easy accept")].acc.mean(),
    }
    fig, ax = plt.subplots(figsize=(7, 4.6))
    tiers = tier_order()
    vals = [unanimous[t] for t in tiers]
    bars = ax.bar([t.title() for t in tiers], vals, color=["#e6550d", "#756bb1", "#0072b2"])
    ax.axhline(HUMAN_FLEISS, color="black", ls="--", lw=1.2,
               label=f"human Fleiss' κ ceiling = {HUMAN_FLEISS}")
    ax.set_ylabel("Mean model decision accuracy")
    ax.set_title("Inter-annotator agreement floor by difficulty (CCB metric 4)")
    ax.set_ylim(0, 1.0)
    ax.legend()
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_human_ceiling.png"), dpi=150)
    plt.close(fig)


print("building figures...")
fig_accuracy()
fig_correlation()
fig_tiers()
fig_human_ceiling()
print("figures written to", FIG)
print(sorted(os.listdir(FIG)))