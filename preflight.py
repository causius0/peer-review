#!/usr/bin/env python3
"""Check everything the remaining Claude runs need, without spending anything.

Verifies, in order:
  1. Anthropic credentials work and the benchmark model is reachable
     (a Models API lookup, which is not billed);
  2. the Review-5K dataset loads (HF_TOKEN) for both splits;
  3. how much of each split is in the paper cache (.paper_cache/);
  4. OpenReview credentials are present (only needed to download test papers);
  5. how far the Claude runs have got, with a cost estimate for what is left.

It then prints the exact commands to run next.

Usage:
  python preflight.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
CACHE = ROOT / ".paper_cache"
MODEL = "claude-haiku-4-5-20251001"  # must match the existing 2,500 reviews
# Haiku 4.5 list price is $1 / $5 per million input / output tokens; the
# Batch API bills half. ~10.3k input tokens per trimmed paper, ~600 output.
BATCH_COST_PER_PAPER = (10_300 * 1.0 + 600 * 5.0) / 1e6 * 0.5

# Where each split's Claude run lives. The train run predates outputs/ being
# the default, so it is resumed in place from outputs/full_run.
RUN_DIRS = {"train": ROOT / "outputs" / "full_run", "test": ROOT / "outputs"}

ok_all = True


def report(ok: bool, label: str, detail: str = "") -> None:
    global ok_all
    ok_all &= ok
    print(f"  [{'ok' if ok else '!!'}] {label}{(' - ' + detail) if detail else ''}")


def check_credentials() -> None:
    print("1. Anthropic credentials")
    import anthropic

    try:
        info = anthropic.Anthropic().models.retrieve(MODEL)
        report(True, f"{MODEL} reachable", getattr(info, "display_name", ""))
    except anthropic.AuthenticationError:
        report(False, "credentials rejected", "set ANTHROPIC_API_KEY in .env, or run `ant auth login`")
    except anthropic.PermissionDeniedError:
        report(False, "this key has no access to the model")
    except anthropic.NotFoundError:
        report(False, f"model {MODEL} not found", "it may have been retired; do not substitute another model")
    except anthropic.APIConnectionError as e:
        report(False, "cannot reach the API", str(e))
    except Exception as e:  # missing credentials surface as a plain error at construction
        report(False, "no usable credentials", f"{type(e).__name__}: {e}")


def check_dataset() -> dict[str, list[str]]:
    print("2. Review-5K dataset")
    from peer_review_2 import load_review_5k

    ids: dict[str, list[str]] = {}
    for split in ("train", "test"):
        try:
            df = load_review_5k(split)
            ids[split] = list(df["id"].drop_duplicates())
            report(True, f"{split}: {len(ids[split])} papers with exactly 4 reviews")
        except Exception as e:
            report(False, f"{split} split failed to load", f"{type(e).__name__}: {e} (check HF_TOKEN)")
    return ids


def check_cache(ids: dict[str, list[str]]) -> dict[str, int]:
    print("3. Paper cache")
    from peer_review_batch import _cache_name

    cached: dict[str, int] = {}
    for split, pids in ids.items():
        have = sum(1 for pid in pids if (CACHE / _cache_name(pid)).is_file())
        cached[split] = have
        report(have == len(pids), f"{split}: {have}/{len(pids)} papers cached")
    return cached


def check_openreview() -> None:
    print("4. OpenReview (only for downloading test papers)")
    present = bool(os.environ.get("OPENREVIEW_USERNAME") and os.environ.get("OPENREVIEW_PASSWORD"))
    report(present, "OPENREVIEW_USERNAME / OPENREVIEW_PASSWORD set")


def reviewed_count(split: str) -> int:
    slug = MODEL + ("_test" if split == "test" else "")
    ledger = RUN_DIRS[split] / f"paper_status_{slug}.csv"
    if not ledger.is_file():
        return 0
    with ledger.open(encoding="utf-8") as fh:
        rows = {r["id"]: r["reviewed_by_claude"] for r in csv.DictReader(fh)}
    return sum(1 for v in rows.values() if v == "REVIEWED")


def check_progress(ids: dict[str, list[str]]) -> None:
    print("5. Claude Haiku 4.5 progress")
    for split, pids in ids.items():
        done = reviewed_count(split)
        left = len(pids) - done
        report(
            left == 0,
            f"{split}: {done}/{len(pids)} reviewed",
            f"{left} left, about ${left * BATCH_COST_PER_PAPER:.2f} in batch mode" if left else "",
        )


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    check_credentials()
    ids = check_dataset()
    if ids:
        check_cache(ids)
    check_openreview()
    if ids:
        check_progress(ids)

    n_train = len(ids.get("train", [])) or 2715
    n_test = len(ids.get("test", [])) or "<N_TEST>"
    print("\nNext steps (each is resumable: rerun the identical command after any interruption):")
    print(f"  python peer_review_batch.py --n-papers {n_train} --seed 42 --cache-only --out-dir outputs/full_run")
    print(f"  python peer_review_batch.py --split test --n-papers {n_test} --mode fetch")
    print(f"  python peer_review_batch.py --split test --n-papers {n_test} --seed 42 --cache-only")
    print("  python rescore.py && python rescore.py --split test")
    print("  python make_figures.py && python make_figures.py --split test")
    print("\nAll checks passed." if ok_all else "\nFix the [!!] items above before spending anything.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
