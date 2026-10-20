#!/usr/bin/env python3
"""Post-hoc rescoring of already-collected peer-review runs. Sends no API calls.

Fixes three problems with the numbers written by the live runners:

1. Ceiling-comparison validity. The runners compute Cohen's kappa between the
   AI decision and the *meta* decision (the paper's actual accept/reject), but
   compare it against Fleiss' kappa computed from *reviewer scores* binarized
   at ACCEPT_THRESHOLD. Those are different quantities on different marginals.
   Here the primary target is the human reviewer-score majority -- the same
   quantity the ceiling is measured on. The meta-decision kappa is still
   reported, but separately.

2. Uncontrolled cross-model comparison. The runners scored different paper
   subsets (random seed-42 samples, first-N cached ids, full set). Here every
   model is also scored on the intersection of all models' paper ids, so the
   ranking table is controlled.

3. No uncertainty. Bootstrap (percentile) confidence intervals for kappa and
   Spearman rho, resampling papers.

Outputs (in --out-dir):
  rescore_summary.csv   one row per model x paper-set (full, common)
  rescore_report.md     readable tables

Usage:
  python rescore.py                       # rescore everything found in outputs/
  python rescore.py --bootstrap 2000
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

ACCEPT_THRESHOLD = 6  # same lean-accept cutoff as peer_review_2.py

# filename stem -> (prefix regex, model slug) for both runner types
FILE_PATTERNS = [
    (re.compile(r"^claude_reviews_(?P<slug>.+)\.csv$"), "claude"),
    (re.compile(r"^reviews_(?P<slug>.+)\.csv$"), "openrouter"),
]


def find_review_csvs(repo_root: Path) -> dict[str, Path]:
    """Largest reviews CSV per model slug across outputs/ and outputs/full_run/.

    Skips _test files and the tiny pilot; when a model has several CSVs
    (pilots, resumptions) the largest is the most complete run.
    """
    best: dict[str, Path] = {}
    for search_dir in (repo_root / "outputs", repo_root / "outputs" / "full_run"):
        if not search_dir.is_dir():
            continue
        for path in search_dir.glob("*.csv"):
            for pattern, _kind in FILE_PATTERNS:
                m = pattern.match(path.name)
                if not m:
                    continue
                slug = m.group("slug")
                if slug.endswith("_test") or slug == "pilot":
                    continue  # test split and pilots scored separately, not merged
                try:
                    n_lines = sum(1 for _ in open(path, encoding="utf-8")) - 1
                except OSError:
                    continue
                if n_lines <= 0:
                    continue
                if slug not in best or n_lines > sum(
                    1 for _ in open(best[slug], encoding="utf-8")
                ) - 1:
                    best[slug] = path
                break
    return best


def load_run(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    dup = df["id"].duplicated().sum()
    if dup:
        print(f"  {path.name}: dropping {dup} duplicate paper rows (kept last)")
        df = df.drop_duplicates("id", keep="last")
    df["ai_rates"] = df["rates"].apply(ast.literal_eval)
    df["human_rates"] = df["human_rates"].apply(ast.literal_eval)
    df["ai_mean_rate"] = df["ai_rates"].apply(np.mean)
    df["human_mean_rate"] = df["human_rates"].apply(np.mean)
    # strict human majority (3+ of 4) from binarized reviewer scores; a 2-2
    # tie counts as reject. This is the target the Fleiss' ceiling lives on.
    df["human_score_majority"] = df["human_rates"].apply(
        lambda r: np.mean(np.asarray(r) >= ACCEPT_THRESHOLD) > 0.5
    )
    df["ai_score_decision"] = df["ai_mean_rate"] >= ACCEPT_THRESHOLD
    df["human_score_binary"] = df["human_mean_rate"] >= ACCEPT_THRESHOLD
    return df


def bootstrap_ci(
    stat_fn, df: pd.DataFrame, n_boot: int, seed: int
) -> tuple[float, float]:
    """Percentile CI for stat_fn(df) by resampling papers with replacement."""
    rng = np.random.default_rng(seed)
    n = len(df)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = stat_fn(df.iloc[idx])
        if np.isfinite(val):
            stats.append(val)
    if not stats:
        return float("nan"), float("nan")
    return tuple(np.percentile(stats, [2.5, 97.5]))


def score(df: pd.DataFrame) -> dict:
    ai = df["ai_score_decision"].astype(bool)
    hs = df["human_score_majority"].astype(bool)
    hd = df["human_decision"].astype(bool)
    out = {
        "n_papers": len(df),
        "kappa_score_majority": cohen_kappa_score(ai, hs),
        "agreement_score_majority": float((ai == hs).mean()),
        "kappa_meta_decision": cohen_kappa_score(ai, hd),
        "agreement_meta_decision": float((ai == hd).mean()),
        "spearman_rate_rho": spearmanr(df["ai_mean_rate"], df["human_mean_rate"]).statistic,
        "ai_mean_leniency": float((df["ai_mean_rate"] - df["human_mean_rate"]).mean()),
        "accept_rate_ai": float(ai.mean()),
        "accept_rate_human_majority": float(hs.mean()),
        "accept_rate_meta": float(hd.mean()),
    }
    return out


def fleiss_on_paper_set(df: pd.DataFrame) -> float:
    """Human inter-reviewer Fleiss' kappa restricted to a specific paper set."""
    rates_mat = np.array(df["human_rates"].tolist())
    binar = (rates_mat >= ACCEPT_THRESHOLD).astype(int)
    table, _ = aggregate_raters(binar)
    return float(fleiss_kappa(table))


def fmt_ci(v: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).parent)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out_dir = args.out_dir or (args.repo_root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = find_review_csvs(args.repo_root)
    if not runs:
        print("no review CSVs found")
        return 1
    print(f"{len(runs)} models found:")
    for slug, path in runs.items():
        print(f"  {slug:55} <- {path.relative_to(args.repo_root)}")

    loaded = {slug: load_run(path) for slug, path in runs.items()}

    # the controlled comparison set: papers every *full-ish* run reviewed.
    # Pilot runs (< MIN_FOR_COMMON papers) are excluded from the intersection
    # definition -- 4 papers not shared by anyone else would zero it.
    MIN_FOR_COMMON = 100
    big = {s: df for s, df in loaded.items() if len(df) >= MIN_FOR_COMMON}
    common_ids = set.intersection(*(set(df["id"]) for df in big.values()))
    print(
        f"\ncommon paper set across {len(big)} full runs "
        f"(models with >= {MIN_FOR_COMMON} papers): {len(common_ids)} papers"
    )

    rows = []
    report_tables = {}
    for scope, subsetter in (
        ("full", lambda df: df),
        ("common", lambda df: df[df["id"].isin(common_ids)]),
    ):
        per_scope = []
        for slug, df_full in loaded.items():
            df = subsetter(df_full)
            if len(df) < 10:
                continue
            s = score(df)
            s["human_fleiss_kappa_set"] = fleiss_on_paper_set(df)
            k_lo, k_hi = bootstrap_ci(
                lambda d: cohen_kappa_score(
                    d["ai_score_decision"].astype(bool),
                    d["human_score_majority"].astype(bool),
                ),
                df, args.bootstrap, args.seed,
            )
            r_lo, r_hi = bootstrap_ci(
                lambda d: spearmanr(d["ai_mean_rate"], d["human_mean_rate"]).statistic,
                df, args.bootstrap, args.seed,
            )
            rows.append({"scope": scope, "model": slug, **s,
                         "kappa_lo": k_lo, "kappa_hi": k_hi,
                         "rho_lo": r_lo, "rho_hi": r_hi})
            per_scope.append((slug, s, k_lo, k_hi, r_lo, r_hi))

        per_scope.sort(key=lambda t: -t[1]["kappa_score_majority"])
        report_tables[scope] = per_scope

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "rescore_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("wrote", summary_path)

    lines = ["# Post-hoc Rescore (no new API calls)", ""]
    lines.append(
        "Primary target: human reviewer-score majority (3+ of 4 reviewers at "
        f"rating >= {ACCEPT_THRESHOLD}); 2-2 ties count as reject. This is the same "
        "quantity as the Fleiss' kappa ceiling. Meta-decision kappa (the runners' "
        "original target) is reported separately. CIs are 95% percentile bootstrap "
        f"over papers ({args.bootstrap} resamples, seed {args.seed})."
    )
    for scope, per_scope in report_tables.items():
        title = {
            "full": "each model on its own full run",
            "common": "all models on the shared paper set (controlled comparison)",
        }[scope]
        lines += ["", f"## {scope}: {title}", ""]
        lines.append("")
        lines.append(
            "| model | n | human Fleiss' κ (same set) | κ vs score-majority [95% CI] | agree | κ vs meta-decision | "
            "ρ rating [95% CI] | leniency (AI−human) | AI accept% | human accept% | meta accept% |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for slug, s, k_lo, k_hi, r_lo, r_hi in per_scope:
            lines.append(
                f"| {slug} | {s['n_papers']} "
                f"| {s['human_fleiss_kappa_set']:.3f} "
                f"| {fmt_ci(s['kappa_score_majority'], k_lo, k_hi)} "
                f"| {s['agreement_score_majority']:.3f} "
                f"| {s['kappa_meta_decision']:.3f} "
                f"| {fmt_ci(s['spearman_rate_rho'], r_lo, r_hi)} "
                f"| {s['ai_mean_leniency']:+.2f} "
                f"| {s['accept_rate_ai']:.1%} "
                f"| {s['accept_rate_human_majority']:.1%} "
                f"| {s['accept_rate_meta']:.1%} |"
            )
    report_path = out_dir / "rescore_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
