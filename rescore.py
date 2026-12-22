#!/usr/bin/env python3
"""Post-hoc scoring of collected peer-review runs. Sends no API calls.

This is the script that produces the paper's numbers. It reads the review CSVs
the runners wrote and scores every model that reviewed the *complete* split;
partial runs are listed and skipped, never mixed in.

Central comparison: model vs. a single human reviewer, on the same target
-------------------------------------------------------------------------
For each paper and each of its 4 reviewers i, hold reviewer i out and form the
target from the other three:

    decision target  : accept if >= 2 of the other 3 ratings are >= 6
    rating target    : mean of the other 3 ratings

The held-out human (rating r_i; decision r_i >= 6) and the model (mean of its
four simulated ratings; decision mean >= 6) are each scored against that same
target, and the four leave-one-out scores are averaged. Because the two sides
face an identical target with identical marginals, the difference
model - human is a like-for-like comparison. Its 95% CI is a paired percentile
bootstrap over papers (the same resampled paper sets are used for the model,
the human baseline and every other model).

Secondary metrics (kept for continuity with earlier reports):
  * Cohen's kappa vs. the 4-reviewer score majority (>= 3 of 4 at >= 6; 2-2 is reject)
  * Cohen's kappa vs. the actual ICLR meta-decision
  * Spearman rho of model mean rating vs. the 4-reviewer mean rating
  * leniency = mean(model mean rating - human mean rating)
  * Fleiss' kappa among the 4 human reviewers on the same paper set

Outputs (in --out-dir; the test split gets a _test suffix):
  rescore_summary.csv     one row per model, plus a "human (single reviewer)" row
  rescore_report.md       readable tables, including skipped partial runs
  rescore_table.tex       the main results table, booktabs, for the paper

Usage:
  python rescore.py                        # train split
  python rescore.py --split test --expected-papers N   # test split
  python rescore.py --bootstrap 2000
"""

from __future__ import annotations

import argparse
import ast
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

ACCEPT_THRESHOLD = 6  # same lean-accept cutoff as peer_review_2.py
EXPECTED_PAPERS = {"train": 2715}  # papers with exactly 4 reviews in Review-5K

FILE_PATTERNS = [
    re.compile(r"^claude_reviews_(?P<slug>.+)\.csv$"),
    re.compile(r"^reviews_(?P<slug>.+)\.csv$"),
]

# Display names used in the report, the LaTeX table and the figures.
DISPLAY_NAMES = {
    "claude-haiku-4-5-20251001": "Claude Haiku 4.5",
    "openrouter_minimax_minimax-m2.7:free": "MiniMax-M2.7",
    "openrouter_minimax_minimax-m3:free": "MiniMax-M3",
    "openrouter_nvidia_nemotron-3-super-120b-a12b:free": "Nemotron-3 Super 120B",
    "openrouter_dots-studio_dots-3-note-preview:free": "dots-3 (preview)",
    "openrouter_glm-4.7-flash": "GLM-4.7-Flash",
    "openrouter_liquid_lfm-2.5-2.6b:free": "LFM-2.5 2.6B",
    "openrouter_stealth_ox-alpha": "ox-alpha",
    "openrouter_z-ai_glm-5.2:free": "GLM-5.2",
}
HUMAN_ROW = "human (single reviewer)"


def display_name(slug: str) -> str:
    return DISPLAY_NAMES.get(slug.removesuffix("_test"), slug)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def find_review_csvs(repo_root: Path, split: str) -> dict[str, Path]:
    """Largest reviews CSV per model slug for one split, across outputs/ and outputs/full_run/."""
    best: dict[str, tuple[int, Path]] = {}
    for search_dir in (repo_root / "outputs", repo_root / "outputs" / "full_run"):
        if not search_dir.is_dir():
            continue
        for path in search_dir.glob("*.csv"):
            for pattern in FILE_PATTERNS:
                m = pattern.match(path.name)
                if not m:
                    continue
                slug = m.group("slug")
                if slug == "pilot" or slug.endswith("_test") != (split == "test"):
                    break
                with open(path, encoding="utf-8") as fh:
                    n_lines = sum(1 for _ in fh) - 1
                if n_lines > 0 and (slug not in best or n_lines > best[slug][0]):
                    best[slug] = (n_lines, path)
                break
    return {slug: path for slug, (_, path) in sorted(best.items())}


def load_run(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    dup = int(df["id"].duplicated().sum())
    if dup:
        print(f"  {path.name}: dropping {dup} duplicate paper rows (kept last)")
        df = df.drop_duplicates("id", keep="last")
    df["ai_rates"] = df["rates"].apply(ast.literal_eval)
    df["human_rates"] = df["human_rates"].apply(ast.literal_eval)
    df = df[df["human_rates"].apply(len) == 4]
    return df.sort_values("id").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Vectorised statistics. Every function takes arrays whose last axis is papers,
# so the same code scores the point estimate (1-D) and all bootstrap
# resamples at once (2-D: resamples x papers).
# --------------------------------------------------------------------------- #
def kappa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cohen's kappa for two binary raters along the last axis."""
    a = a.astype(float)
    b = b.astype(float)
    po = (a == b).mean(-1)
    pa, pb = a.mean(-1), b.mean(-1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (po - pe) / (1 - pe)


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rho (average ranks for ties) along the last axis."""
    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True)
    ry = ry - ry.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / np.sqrt((rx**2).sum(-1) * (ry**2).sum(-1))


@dataclass
class PaperSet:
    """Human labels for a fixed, ordered set of papers."""

    ids: np.ndarray
    H: np.ndarray  # papers x 4 human ratings
    meta: np.ndarray  # actual ICLR decision (bool)

    @property
    def n(self) -> int:
        return len(self.ids)

    def loo_targets(self, idx: np.ndarray | None = None):
        """For each held-out reviewer i: (rating_i, decision_i, other3 mean, other3 majority)."""
        H = self.H if idx is None else self.H[idx]  # (..., papers, 4)
        B = H >= ACCEPT_THRESHOLD
        out = []
        for i in range(4):
            others = np.delete(np.arange(4), i)
            out.append(
                (
                    H[..., i],
                    B[..., i],
                    H[..., others].mean(-1),
                    B[..., others].sum(-1) >= 2,
                )
            )
        return out


def human_loo(ps: PaperSet, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Single held-out reviewer vs. the other three, averaged over the four hold-outs."""
    ks, rs = [], []
    for r_i, d_i, mean3, maj3 in ps.loo_targets(idx):
        ks.append(kappa(d_i, maj3))
        rs.append(spearman(r_i, mean3))
    return {"kappa_loo": np.mean(ks, 0), "rho_loo": np.mean(rs, 0)}


def model_metrics(ps: PaperSet, ai: np.ndarray, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """All model metrics; `ai` is papers x 4 simulated ratings aligned to ps.ids."""
    A = ai if idx is None else ai[idx]
    H = ps.H if idx is None else ps.H[idx]
    meta = ps.meta if idx is None else ps.meta[idx]
    ai_mean = A.mean(-1)
    ai_dec = ai_mean >= ACCEPT_THRESHOLD
    h_mean = H.mean(-1)
    maj4 = (H >= ACCEPT_THRESHOLD).sum(-1) >= 3

    ks, rs = [], []
    for _r_i, _d_i, mean3, maj3 in ps.loo_targets(idx):
        ks.append(kappa(ai_dec, maj3))
        rs.append(spearman(ai_mean, mean3))
    return {
        "kappa_loo": np.mean(ks, 0),
        "rho_loo": np.mean(rs, 0),
        "kappa_maj4": kappa(ai_dec, maj4),
        "agree_maj4": (ai_dec == maj4).mean(-1),
        "kappa_meta": kappa(ai_dec, meta),
        "agree_meta": (ai_dec == meta).mean(-1),
        "rho_mean4": spearman(ai_mean, h_mean),
        "leniency": (ai_mean - h_mean).mean(-1),
        "accept_rate_ai": ai_dec.mean(-1),
    }


def ci(samples: np.ndarray) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if not len(s):
        return float("nan"), float("nan")
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(lo), float(hi)


def fleiss_on(H: np.ndarray) -> float:
    table, _ = aggregate_raters((H >= ACCEPT_THRESHOLD).astype(int))
    return float(fleiss_kappa(table))


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def fmt_ci(v: float, lo: float, hi: float, digits: int = 3, sign: bool = False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


def write_tex(summary: pd.DataFrame, path: Path, split: str, n: int) -> None:
    """Main results table: the leave-one-out comparison first, then the secondary metrics."""
    rows = summary.copy()
    human = rows[rows["model"] == HUMAN_ROW].iloc[0]
    models = rows[rows["model"] != HUMAN_ROW]

    def cell(v, lo, hi, bold=False, sign=False):
        f = "{:+.3f}" if sign else "{:.3f}"
        core = f.format(v)
        if bold:
            core = rf"\textbf{{{core}}}"
        return rf"{core} {{\scriptsize[{f.format(lo)}, {f.format(hi)}]}}"

    lines = [
        r"\begin{tabular}{l ll ll rr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Accept/reject ($\kappa$, LOO)} & \multicolumn{2}{c}{Rating ($\rho$, LOO)} & & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Reviewer & $\kappa$ & $\Delta$ vs.\ human & $\rho$ & $\Delta$ vs.\ human & Leniency & Accept \% \\",
        r"\midrule",
        rf"Single human reviewer & {cell(human.kappa_loo, human.kappa_loo_lo, human.kappa_loo_hi)} & --- "
        rf"& {cell(human.rho_loo, human.rho_loo_lo, human.rho_loo_hi)} & --- & 0.00 & {100 * human.accept_rate_ai:.1f} \\",
        r"\midrule",
    ]
    for _, r in models.sort_values("rho_loo", ascending=False).iterrows():
        lines.append(
            rf"{r.display} & {cell(r.kappa_loo, r.kappa_loo_lo, r.kappa_loo_hi)} "
            rf"& {cell(r.dkappa, r.dkappa_lo, r.dkappa_hi, bold=r.dkappa_lo > 0, sign=True)} "
            rf"& {cell(r.rho_loo, r.rho_loo_lo, r.rho_loo_hi)} "
            rf"& {cell(r.drho, r.drho_lo, r.drho_hi, bold=r.drho_lo > 0, sign=True)} "
            rf"& {r.leniency:+.2f} & {100 * r.accept_rate_ai:.1f} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    header = (
        f"% Generated by rescore.py --split {split} (n = {n} papers). Do not edit by hand.\n"
    )
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).parent)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument(
        "--expected-papers",
        type=int,
        default=None,
        help="papers a complete run must cover (default 2715 for train; "
        "required for test - preflight.py prints the number)",
    )
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out_dir = args.out_dir or (args.repo_root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_test" if args.split == "test" else ""

    runs = find_review_csvs(args.repo_root, args.split)
    if not runs:
        print(f"no review CSVs found for split {args.split}")
        return 1
    loaded = {slug: load_run(path) for slug, path in runs.items()}

    # ---- which runs are complete ------------------------------------------ #
    universe = set().union(*(set(df["id"]) for df in loaded.values()))
    expected = args.expected_papers or EXPECTED_PAPERS.get(args.split)
    if expected is None:
        p.error(f"--expected-papers is required for --split {args.split} (see preflight.py)")
    complete = {s: df for s, df in loaded.items() if len(df) == expected and set(df["id"]) == universe}
    partial = {s: df for s, df in loaded.items() if s not in complete}
    if len(universe) != expected:
        print(f"warning: runs cover {len(universe)} distinct papers, expected {expected}")
    print(f"{args.split}: {len(complete)} complete run(s) of {expected} papers")
    for slug, df in loaded.items():
        tag = "complete" if slug in complete else f"PARTIAL ({len(df)}/{expected}) - excluded"
        print(f"  {slug:55} {tag:28} <- {runs[slug].relative_to(args.repo_root)}")
    if not complete:
        print("nothing complete to score")
        return 1

    # ---- the paper set, identical for every complete model ---------------- #
    ref = next(iter(complete.values()))
    ps = PaperSet(
        ids=ref["id"].to_numpy(),
        H=np.array(ref["human_rates"].tolist(), dtype=float),
        meta=ref["human_decision"].astype(bool).to_numpy(),
    )
    ai_by_model = {}
    for slug, df in complete.items():
        assert (df["id"].to_numpy() == ps.ids).all(), slug
        ai_by_model[slug] = np.array(df["ai_rates"].tolist(), dtype=float)

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, ps.n, size=(args.bootstrap, ps.n))  # shared by every model

    # ---- human baseline ----------------------------------------------------- #
    h_pt = human_loo(ps)
    h_bs = human_loo(ps, idx)
    maj4 = (ps.H >= ACCEPT_THRESHOLD).sum(-1) >= 3
    human_row = {
        "model": HUMAN_ROW,
        "display": "Single human reviewer",
        "n_papers": ps.n,
        "kappa_loo": float(h_pt["kappa_loo"]),
        "rho_loo": float(h_pt["rho_loo"]),
        "accept_rate_ai": float((ps.H >= ACCEPT_THRESHOLD).mean()),
        "accept_rate_human_majority": float(maj4.mean()),
        "accept_rate_meta": float(ps.meta.mean()),
        "human_fleiss_kappa": fleiss_on(ps.H),
        "leniency": 0.0,
    }
    human_row["kappa_loo_lo"], human_row["kappa_loo_hi"] = ci(h_bs["kappa_loo"])
    human_row["rho_loo_lo"], human_row["rho_loo_hi"] = ci(h_bs["rho_loo"])

    # ---- models ------------------------------------------------------------- #
    rows = [human_row]
    for slug, ai in ai_by_model.items():
        pt = {k: float(v) for k, v in model_metrics(ps, ai).items()}
        bs = model_metrics(ps, ai, idx)
        row = {"model": slug, "display": display_name(slug), "n_papers": ps.n, **pt}
        for k in ("kappa_loo", "rho_loo", "kappa_maj4", "kappa_meta", "rho_mean4", "leniency"):
            row[f"{k}_lo"], row[f"{k}_hi"] = ci(bs[k])
        row["dkappa"] = pt["kappa_loo"] - human_row["kappa_loo"]
        row["drho"] = pt["rho_loo"] - human_row["rho_loo"]
        row["dkappa_lo"], row["dkappa_hi"] = ci(bs["kappa_loo"] - h_bs["kappa_loo"])
        row["drho_lo"], row["drho_hi"] = ci(bs["rho_loo"] - h_bs["rho_loo"])
        row["accept_rate_human_majority"] = human_row["accept_rate_human_majority"]
        row["accept_rate_meta"] = human_row["accept_rate_meta"]
        row["human_fleiss_kappa"] = human_row["human_fleiss_kappa"]
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary_path = out_dir / f"rescore_summary{suffix}.csv"
    summary.to_csv(summary_path, index=False)
    write_tex(summary, out_dir / f"rescore_table{suffix}.tex", args.split, ps.n)

    # ---- markdown report ---------------------------------------------------- #
    h = human_row
    L = [
        f"# Rescore: {args.split} split (no new API calls)",
        "",
        f"Paper set: {ps.n} papers, identical for every model below. Runs that did not "
        f"review all {expected} papers are excluded (listed at the end). CIs are 95% "
        f"percentile bootstrap over papers ({args.bootstrap} resamples, seed {args.seed}); "
        "differences vs. the human use paired resamples.",
        "",
        "## Main comparison: model vs. a single human reviewer (leave-one-out)",
        "",
        "Target for each held-out reviewer i: the other three reviewers "
        f"(decision: >= 2 of 3 rate >= {ACCEPT_THRESHOLD}; rating: their mean). "
        "Both the held-out human and the model are scored against it; scores are "
        "averaged over the four hold-outs.",
        "",
        "| reviewer | κ LOO [95% CI] | Δκ vs human [95% CI] | ρ LOO [95% CI] | Δρ vs human [95% CI] | leniency | accept % |",
        "|---|---|---|---|---|---|---|",
        f"| **{HUMAN_ROW}** | {fmt_ci(h['kappa_loo'], h['kappa_loo_lo'], h['kappa_loo_hi'])} | — "
        f"| {fmt_ci(h['rho_loo'], h['rho_loo_lo'], h['rho_loo_hi'])} | — | 0.00 | {h['accept_rate_ai']:.1%} |",
    ]
    model_rows = summary[summary["model"] != HUMAN_ROW].sort_values("rho_loo", ascending=False)
    for _, r in model_rows.iterrows():
        L.append(
            f"| {r.display} | {fmt_ci(r.kappa_loo, r.kappa_loo_lo, r.kappa_loo_hi)} "
            f"| {fmt_ci(r.dkappa, r.dkappa_lo, r.dkappa_hi, sign=True)} "
            f"| {fmt_ci(r.rho_loo, r.rho_loo_lo, r.rho_loo_hi)} "
            f"| {fmt_ci(r.drho, r.drho_lo, r.drho_hi, sign=True)} "
            f"| {r.leniency:+.2f} | {r.accept_rate_ai:.1%} |"
        )
    L += [
        "",
        "## Secondary metrics",
        "",
        f"Human Fleiss' κ among the 4 reviewers on this set: {h['human_fleiss_kappa']:.3f}. "
        f"Accept rates: single reviewer {h['accept_rate_ai']:.1%}, 4-reviewer majority "
        f"{h['accept_rate_human_majority']:.1%}, ICLR meta-decision {h['accept_rate_meta']:.1%}.",
        "",
        "| model | κ vs 4-reviewer majority [95% CI] | agree | κ vs meta-decision [95% CI] | ρ vs 4-reviewer mean [95% CI] | leniency [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in model_rows.iterrows():
        L.append(
            f"| {r.display} | {fmt_ci(r.kappa_maj4, r.kappa_maj4_lo, r.kappa_maj4_hi)} | {r.agree_maj4:.3f} "
            f"| {fmt_ci(r.kappa_meta, r.kappa_meta_lo, r.kappa_meta_hi)} "
            f"| {fmt_ci(r.rho_mean4, r.rho_mean4_lo, r.rho_mean4_hi)} "
            f"| {fmt_ci(r.leniency, r.leniency_lo, r.leniency_hi, digits=2, sign=True)} |"
        )
    if partial:
        L += ["", "## Excluded (incomplete) runs", ""]
        for slug, df in partial.items():
            L.append(f"- {display_name(slug)} (`{slug}`): {len(df)} of {expected} papers")
    report_path = out_dir / f"rescore_report{suffix}.md"
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", summary_path, report_path, out_dir / f"rescore_table{suffix}.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
