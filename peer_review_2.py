# -*- coding: utf-8 -*-
"""Claude-as-peer-reviewer benchmark on the ICLR-2024 Review-5K dataset.

Originally a Colab notebook; converted to a standalone script that runs in a
local conda environment.

Pipeline
--------
1. Load the Review-5K benchmark (ICLR 2024 papers + human reviews) from Hugging Face.
2. Work through the sample in batches of `--batch-size` (default 20): fetch that
   batch's PDFs from OpenReview and convert them to Markdown in memory (Markdown
   preserves headings/lists/tables, which Claude parses far more reliably than a
   flat pypdf/pdfminer text dump).
3. Review the batch with Claude via a pydantic-ai Agent that enforces a typed
   JSON schema (`ReviewOutput`) and re-asks the model on validation failure, then
   drop the paper text and move to the next batch. Paper text never touches disk
   and never reaches the output CSV — only the AI reviews are persisted.
4. Compare Claude's decisions/ratings against the human ground truth and write
   CSV + Markdown reports.

Setup
-----
    conda create -n peer-review python=3.10
    conda activate peer-review
    pip install -r requirements.txt

Credentials (environment variables, or a `.env` file next to this script):
    HF_TOKEN              Hugging Face token (Review-5K is a gated dataset)
    OPENREVIEW_USERNAME   OpenReview account email
    OPENREVIEW_PASSWORD   OpenReview password
    ANTHROPIC_API_KEY     Claude API key (read by pydantic-ai)

Usage
-----
    python peer_review_2.py --n-papers 3
    python peer_review_2.py --n-papers 50 --model claude-haiku-4-5-20251001

Rate limits are handled reactively: a 429/529 is retried after the server's
`retry-after` delay (or a doubling 10s/20s/40s backoff if the header is absent),
so there is no fixed pause between calls. Use `--sleep` to add one anyway if a
large batch keeps tripping limits.

Long runs are safe to interrupt. Every review is appended and fsynced to
`outputs/reviews_<model>.jsonl` the moment the model returns it, and a rerun
with the same `--seed` skips whatever is already in that log. Delete the file
to start over.

Papers are re-fetched on every run by default. Pass `--cache-dir PATH` to keep
the converted Markdown on disk and reuse it across runs — worth it only when you
expect to re-review the same papers, since it trades disk I/O for downloads.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import os
import random
import sys
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

# data + paper fetching
import openreview
from huggingface_hub import login
from markitdown import MarkItDown

# pydantic-ai structured output
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelHTTPError
from pydantic_ai.models.anthropic import AnthropicModel

# metrics
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

# Optional: load credentials from a .env file sitting next to this script.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:  # python-dotenv not installed — env vars must be exported
    pass


DEFAULT_MODEL = "claude-haiku-4-5-20251001"  # cheap for debugging; swap to Opus for final numbers
ACCEPT_THRESHOLD = 6  # ICLR scores >= 6 count as lean-accept

RETRYABLE_STATUS = {429, 529}  # rate limited, overloaded
MAX_BACKOFF_SECONDS = 60.0  # matches the anthropic SDK's own retry-after cap

ICLR_SYSTEM_PROMPT = """You are an expert reviewer for ICLR 2024, one of the top \
machine learning conferences. You evaluate submissions with the rigor of a \
senior program-committee member. You will be given the full text of a paper and \
nothing else (no human reviews). Review it according to the framework below and \
return your assessment as strict JSON.

# 0. Pre-Review Calibration
- Venue bar: ICLR 2024 accepts ~31% of submissions. Judge against the "top 31% \
of ML submissions," not against abstract quality. Accept (oral) ~ top 2%; \
Accept (spotlight) ~ top 5%; Accept (poster) ~ next 25%; everything below is Reject.
- Identify the research type (empirical / theoretical / methods-systems); the \
evidence bar differs across these.
- Identify the simplest obvious baseline a skeptical reader would propose, and \
check whether the paper addresses it.

# 1. Summary
Form your own one-paragraph understanding of the problem, approach, claimed \
contribution, novelty, and significance. Do not paraphrase the abstract.

# 2. Rapid Verification Checklist
Check: claim-evidence mapping, baseline completeness, ablation coverage, \
statistical rigor (multiple seeds / error bars), reproducibility (code, \
hyperparameters), and whether the obvious alternative is addressed.

# 3. Major Concerns (assess each)
- Contribution & novelty vs. closest prior work; full paper vs. workshop level.
- Experimental evaluation: does scale match the claims; strong, fair, recent \
baselines; variance reported; measured vs. extrapolated results distinguished.
- Methods: hyperparameters justified; enough detail to replicate; proofs \
correct (theory) or setup fully described (empirical).
- Reproducibility: code, data availability, seeds, training details.
- Results & interpretation: do results support claims; honest reporting; \
internally consistent tables/figures.
- Discussion: limitations prominent; conclusions scoped to evidence.

# 4. Decision
Choose exactly one tier and map it to a boolean `decision` (accept = true):
  "Reject" -> false
  "Accept (poster)" / "Accept (spotlight)" / "Accept (oral)" -> true
Provide an integer acceptance_probability (0-100) and a confidence level.
Also emit four independent overall ratings on the ICLR 1-10 scale (simulate four \
reviewers; reflect genuine uncertainty/variance, do not output four identical \
numbers unless the paper is unambiguous).

# Output format
Respond with ONLY a single valid JSON object, no markdown fences, no prose \
outside it:
{
  "tier": "Reject" | "Accept (poster)" | "Accept (spotlight)" | "Accept (oral)",
  "decision": true | false,
  "acceptance_probability": <integer 0-100>,
  "rates": [<int 1-10>, <int 1-10>, <int 1-10>, <int 1-10>],
  "confidence": "Low" | "Medium" | "High",
  "major_concerns": ["<concern>", "..."],
  "comments": "<concise justification of the decision>"
}
"""


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
def require_env(name: str) -> str:
    """Read a required environment variable or exit with an actionable message."""
    value = os.environ.get(name)
    if not value:
        sys.exit(
            f"Missing environment variable {name}.\n"
            f"Set it in your shell or add it to a .env file next to this script."
        )
    return value


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_review_5k(split: str = "train") -> pd.DataFrame:
    """Load the ICLR-2024 Review-5K benchmark and explode it to one review per row.

    `split` selects the HF split file ("train" or "test").
    Defaults to train so existing runs are unaffected.

    Cleaning steps:
      - `decision` -> boolean ("Accept*" = accepted).
      - Keep only papers with exactly 4 human reviews.
      - Explode the 4 reviews per paper into one row each.

    The raw frame is deliberately not dumped to CSV: it carries the full text of
    ~20k human reviews, and serialising that on every run cost more than the
    benchmark itself.
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token)  # Review-5K is gated; anonymous access will 401

    splits = {"train": "data/train.jsonl", "test": "data/test.jsonl"}
    if split not in splits:
        raise ValueError(f"unknown Review-5K split: {split!r}")
    # Prefer a local mirror (./data/<split>.jsonl) when present: the gated
    # HF read flakes under parallel startups. Fall back to hf:// otherwise.
    local = Path(__file__).with_name("data") / splits[split].split("/", 1)[1]
    source = str(local) if local.is_file() else (
        "hf://datasets/WestlakeNLP/Review-5K/" + splits[split]
    )
    df = pd.read_json(source, lines=True)[["id", "title", "review_contexts", "rates", "decision"]]

    df["decision"] = df["decision"].str.contains("Accept", regex=True)
    df["review"] = df["review_contexts"].apply(lambda x: [r["content"] for r in x])

    # Filter to exactly-4-review papers *before* exploding, so the mask stays
    # aligned with the frame it indexes.
    df = df[df["review"].apply(len) == 4]

    review_df = (
        df.explode("review")[["id", "title", "review", "rates", "decision"]]
        .dropna()
        .reset_index(drop=True)
    )
    review_df["review_length"] = review_df["review"].str.len()
    return review_df


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def _json_default(obj):
    """Make numpy scalars from pandas JSON-serialisable."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


class ReviewStore:
    """Append-only JSONL checkpoint — one AI review per line, fsynced on write.

    Every review is durable the moment the model returns it, so an interrupted
    run loses at most the one review in flight. Parquet is deliberately *not*
    used as the live log: it is columnar and written whole-file, so it cannot
    append a row cheaply. `to_frame()` consolidates the log at the end, and
    `main()` writes the parquet/CSV from there.

    Delete the .jsonl to start a run over from scratch.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = asyncio.Lock()
        self._fh = None

    def completed_ids(self) -> set:
        """Paper ids already reviewed in a previous run, for resuming."""
        if not self.path.exists():
            return set()
        done = set()
        with self.path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    # A crash mid-write can leave one truncated line; skip it.
                    print(f"  warning: malformed line {line_no} in {self.path.name}")
        return done

    def __enter__(self) -> "ReviewStore":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    async def append(self, record: dict) -> None:
        """Write one review and force it to disk before returning."""
        assert self._fh is not None, "use ReviewStore as a context manager"
        line = json.dumps(record, default=_json_default, ensure_ascii=False)
        async with self._lock:  # serialise concurrent writers
            self._fh.write(line + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())  # survive a power cut, not just a crash

    def to_frame(self) -> pd.DataFrame:
        """Read the whole log back, tolerating a truncated final line."""
        records = []
        if not self.path.exists():
            return pd.DataFrame(records)
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# Paper text (PDF -> Markdown)
# --------------------------------------------------------------------------- #
class PaperFetcher:
    """Fetch OpenReview PDFs and convert them to Markdown.

    `cache_dir=None` (the default) keeps everything in memory: the caller holds
    the text only for as long as it takes to review the paper, then drops it. An
    explicit cache_dir persists the converted Markdown so a later run can skip
    the download, at the cost of a write per paper plus a read per review.
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        self._md = MarkItDown()
        self._client = openreview.api.OpenReviewClient(
            baseurl="https://api2.openreview.net",
            username=require_env("OPENREVIEW_USERNAME"),
            password=require_env("OPENREVIEW_PASSWORD"),
        )
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, paper_id: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe = hashlib.sha1(paper_id.encode()).hexdigest()[:16]
        return self.cache_dir / f"{safe}.md"

    def fetch(self, paper_id: str, retries: int = 3) -> Optional[str]:
        """Return the paper's Markdown text, or None if it can't be fetched."""
        cached = self._cache_path(paper_id)
        if cached is not None and cached.exists():
            print("cache hit:", paper_id)
            return cached.read_text(encoding="utf-8")

        for attempt in range(retries):
            try:
                pdf_content = self._client.get_pdf(id=paper_id)
                result = self._md.convert_stream(
                    BytesIO(pdf_content), file_extension=".pdf"
                )
                print("fetched + converted:", paper_id)
                if cached is not None:
                    cached.write_text(result.text_content, encoding="utf-8")
                return result.text_content
            except Exception as e:  # broad: also catches network errors
                print(
                    f"  attempt {attempt + 1}/{retries} failed for {paper_id}: "
                    f"{type(e).__name__}"
                )
                time.sleep(2 * (attempt + 1))  # brief backoff, then retry
        print("  giving up on", paper_id)
        return None

    def fetch_batch(self, paper_ids: list[str]) -> dict[str, str]:
        """Fetch one batch of papers, skipping any that can't be retrieved.

        Only a batch's worth of text is ever resident, so peak memory is bounded
        by `--batch-size` (~20 papers, a couple of MB) no matter how many papers
        the run covers.
        """
        texts: dict[str, str] = {}
        for pid in paper_ids:
            text = self.fetch(pid)
            if text is not None:
                texts[pid] = text
        return texts


# --------------------------------------------------------------------------- #
# Claude as reviewer (CBC ICLR framework + pydantic-ai)
# --------------------------------------------------------------------------- #
class ReviewOutput(BaseModel):
    """Schema Claude must return. pydantic-ai validates/retries until it matches."""

    tier: Literal["Reject", "Accept (poster)", "Accept (spotlight)", "Accept (oral)"]
    decision: bool
    acceptance_probability: int = Field(ge=0, le=100)
    rates: list[int] = Field(min_length=4, max_length=4)
    confidence: Literal["Low", "Medium", "High"]
    major_concerns: list[str]
    comments: str


@lru_cache  # one agent per model name, reused across calls
def get_agent(model: str = DEFAULT_MODEL) -> Agent:
    return Agent(
        AnthropicModel(model),
        output_type=ReviewOutput,
        system_prompt=ICLR_SYSTEM_PROMPT,
        retries=2,  # re-ask the model if the output fails validation
    )


async def review_paper(paper_text: str, model: str = DEFAULT_MODEL) -> ReviewOutput:
    result = await get_agent(model).run(f"Full paper text:\n\n{paper_text}")
    return result.output


def retry_after_seconds(headers: Optional[dict]) -> Optional[float]:
    """Read the server's requested retry delay from response headers.

    Mirrors the anthropic SDK's own header parsing: prefer the more precise
    `retry-after-ms`, fall back to `retry-after` in seconds. `ModelHTTPError`
    lowercases header names, so no case handling is needed. Returns None when
    the header is missing, unparseable, or outside a sane range.
    """
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw = headers.get(name)
        if raw is None:
            continue
        try:
            seconds = float(raw) / scale
        except (TypeError, ValueError):
            continue  # `retry-after` may be an HTTP date; fall through to backoff
        if 0 < seconds <= MAX_BACKOFF_SECONDS:
            return seconds
    return None


async def review_paper_with_backoff(
    paper_text: str,
    model: str,
    paper_id: str,
    max_attempts: int,
    base_wait: float,
) -> ReviewOutput:
    """Review a paper, waiting and retrying only when the API reports a rate limit.

    Waits for the server's `retry-after` when provided, otherwise backs off
    `base_wait`, doubling per consecutive failure and capped at
    MAX_BACKOFF_SECONDS. Non-retryable statuses (400/401/404/...) raise
    immediately — those will not succeed on a retry.
    """
    for attempt in range(max_attempts):
        try:
            return await review_paper(paper_text, model=model)
        except ModelHTTPError as e:
            if e.status_code not in RETRYABLE_STATUS or attempt == max_attempts - 1:
                raise
            wait = retry_after_seconds(e.headers)
            source = "retry-after" if wait is not None else "backoff"
            if wait is None:
                wait = min(base_wait * (2**attempt), MAX_BACKOFF_SECONDS)
            # Jitter so concurrent workers don't all retry on the same tick.
            wait += random.uniform(0, 1)
            print(
                f"  {paper_id}: HTTP {e.status_code}, retrying in {wait:.1f}s "
                f"({source}, attempt {attempt + 1}/{max_attempts})"
            )
            await asyncio.sleep(wait)
    raise AssertionError("unreachable: loop either returns or raises")


# --------------------------------------------------------------------------- #
# Pilot run
# --------------------------------------------------------------------------- #
async def review_batch(
    rows: list,
    paper_texts: dict[str, str],
    store: ReviewStore,
    model: str,
    concurrency: int,
    sleep_between: float,
    max_chars: int,
    max_attempts: int,
    retry_wait: float,
    total: int,
    done_before: int,
) -> int:
    """Review one batch of papers and checkpoint each the instant the model returns.

    `paper_texts` is consumed as it goes: each task pops its own paper out of the
    dict once it holds the semaphore, so the text is freed as soon as its review
    is written rather than lingering until the batch ends. Only the review is
    persisted — the paper text is never written anywhere. Returns the number of
    reviews written.
    """
    sem = asyncio.Semaphore(concurrency)
    written = 0
    finished = done_before

    async def review_one(row) -> None:
        nonlocal written, finished
        if row["id"] not in paper_texts:
            return
        async with sem:
            # Pop inside the semaphore so the text drops out of the batch dict
            # as soon as this paper is done with it.
            text = paper_texts.pop(row["id"])
            if max_chars > 0:
                text = text[:max_chars]
            try:
                review = await review_paper_with_backoff(
                    text,
                    model=model,
                    paper_id=row["id"],
                    max_attempts=max_attempts,
                    base_wait=retry_wait,
                )
            except Exception as e:
                # Retries exhausted or a non-retryable error: skip this paper
                # rather than killing the whole run.
                finished += 1
                print(f"[{finished}/{total}] {row['id']} FAILED: {e}")
                return
            finally:
                text = None  # release before the next paper takes the semaphore
            # Optional extra pacing on top of the reactive retries above.
            if sleep_between > 0:
                await asyncio.sleep(sleep_between)

        record = review.model_dump()
        record.update(
            id=row["id"],
            model=model,
            human_decision=bool(row["decision"]),
            human_rates=row["rates"],
            reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        await store.append(record)
        written += 1
        finished += 1
        print(f"[{finished}/{total}] saved {row['id']}")

    await asyncio.gather(*[review_one(row) for row in rows])
    return written


async def run_pilot(
    pending: list[str],
    rows_by_id: dict,
    fetcher: "PaperFetcher",
    store: ReviewStore,
    batch_size: int,
    model: str,
    concurrency: int,
    sleep_between: float,
    max_chars: int,
    max_attempts: int,
    retry_wait: float,
) -> int:
    """Fetch -> review -> discard, `batch_size` papers at a time.

    Fetching the whole sample up front meant one Markdown file written per paper
    and read back again at review time; on a few thousand papers that disk churn
    dominated the run. Batching keeps the text in memory for exactly as long as
    it is needed and throws it away once the batch has been reviewed.
    """
    total = len(pending)
    n_batches = (total + batch_size - 1) // batch_size
    written = 0
    done = 0

    for batch_no, start in enumerate(range(0, total, batch_size), 1):
        batch = pending[start : start + batch_size]
        print(f"\n-- batch {batch_no}/{n_batches}: fetching {len(batch)} papers")
        texts = fetcher.fetch_batch(batch)
        missing = len(batch) - len(texts)
        if missing:
            print(f"  {missing} paper(s) could not be fetched; skipping them")

        written += await review_batch(
            [rows_by_id[pid] for pid in batch if pid in texts],
            texts,
            store,
            model=model,
            concurrency=concurrency,
            sleep_between=sleep_between,
            max_chars=max_chars,
            max_attempts=max_attempts,
            retry_wait=retry_wait,
            total=total,
            done_before=done,
        )
        texts.clear()  # review_batch already popped the reviewed ones
        done += len(batch)

    return written


# --------------------------------------------------------------------------- #
# Benchmark metrics
# --------------------------------------------------------------------------- #
def decision_kappa(human, ai) -> float:
    """Cohen's kappa on accept/reject, or nan when it is mathematically undefined.

    Two small-sample traps, both hit routinely on a 3-paper pilot:
      - If only one class appears, the confusion matrix collapses to 1x1 and
        sklearn warns about its shape. Passing explicit `labels` keeps it 2x2.
      - If *both* raters are constant *and* agree, expected agreement is 1 and
        kappa divides 0/0. That is genuinely undefined, not a bug, so screen for
        it rather than letting numpy emit a RuntimeWarning and return nan.
    """
    if len(set(human) | set(ai)) < 2:
        return float("nan")
    return float(cohen_kappa_score(human, ai, labels=[False, True]))


def safe_corr(fn, x, y) -> tuple[float, float]:
    """Run a scipy correlation, returning (nan, nan) where it is undefined.

    scipy warns and yields nan for constant input or n < 2 — both expected on
    tiny pilot runs, so check up front instead of surfacing the warning.
    """
    if len(x) < 2 or x.nunique() < 2 or y.nunique() < 2:
        return float("nan"), float("nan")
    stat, p = fn(x, y)
    return float(stat), float(p)


def human_upper_bound(paper_df: pd.DataFrame) -> tuple[float, np.ndarray, np.ndarray]:
    """Inter-reviewer agreement — the ceiling Claude's kappa is measured against.

    Binarise each of the 4 reviewer scores at the ICLR lean-accept threshold and
    compute Fleiss' kappa (Cohen's kappa generalised to >2 raters).
    """
    rates_mat = np.array(paper_df["rates"].tolist())  # (n_papers, 4 reviewers)
    binar = (rates_mat >= ACCEPT_THRESHOLD).astype(int)  # 1 = lean accept

    table, _ = aggregate_raters(binar)  # per-paper accept/reject counts
    kappa = fleiss_kappa(table)
    unanimous = (binar.sum(axis=1) == 0) | (binar.sum(axis=1) == 4)
    return kappa, unanimous, rates_mat


def difficulty_tier(x: float, q20: float, q80: float) -> str:
    if x <= q20:
        return "1 easy reject (bottom 20%)"
    if x >= q80:
        return "3 easy accept (top 20%)"
    return "2 hard (middle 60%)"


def print_qualitative(res_df: pd.DataFrame, review_df: pd.DataFrame) -> None:
    """Does Claude catch the crucial weakness on high-disagreement rejects?

    Manual reading, not a metric — substantive overlap matters more than length.
    """
    reviews_by_id = review_df.groupby("id")["review"].apply(list)
    focus = res_df[~res_df["human_decision"]].nlargest(5, "human_rate_std")

    for _, r in focus.iterrows():
        print("=" * 80)
        print(f"{r['id']}  human rates={r['human_rates']}  AI decision={r['decision']}")
        print("\nClaude major concerns:")
        for c in r["major_concerns"]:
            print("  -", c)
        print("\nHuman reviews (truncated):")
        for hr in reviews_by_id.get(r["id"], []):
            print("  •", hr[:400].replace("\n", " "), "...")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_reports(
    res_df: pd.DataFrame,
    summary: pd.DataFrame,
    model: str,
    agree: float,
    kappa: float,
    human_kappa: float,
    unanimous: np.ndarray,
    rates_mat: np.ndarray,
    out_dir: Path,
) -> None:
    metrics_csv = out_dir / "benchmark_metrics.csv"

    # safe_corr yields nan rather than warning when a run is too small or flat
    rho_prob, p_prob = safe_corr(
        spearmanr, res_df["acceptance_probability"], res_df["human_mean_rate"]
    )
    rho_rate, p_rate = safe_corr(
        spearmanr, res_df["ai_mean_rate"], res_df["human_mean_rate"]
    )
    r_rate, pr_rate = safe_corr(
        pearsonr, res_df["ai_mean_rate"], res_df["human_mean_rate"]
    )

    row = {
        "created_at": datetime.datetime.now(datetime.timezone.utc),
        "model": model,
        "n_papers": int(len(res_df)),
        "decision_agreement": float(agree),
        "cohen_kappa": float(kappa),
        "spearman_prob_rho": float(rho_prob),
        "spearman_prob_p": float(p_prob),
        "spearman_rate_rho": float(rho_rate),
        "spearman_rate_p": float(p_rate),
        "pearson_rate_r": float(r_rate),
        "pearson_rate_p": float(pr_rate),
        "human_fleiss_kappa": float(human_kappa),
        "unanimous_frac": float(unanimous.mean()),
        "mean_reviewer_std": float(rates_mat.std(axis=1).mean()),
    }

    # append one row per run; write the header only when the file is new
    pd.DataFrame([row]).to_csv(
        metrics_csv, mode="a", header=not metrics_csv.exists(), index=False
    )

    # tier breakdown to its own csv
    slug = model.replace("/", "_")
    summary.reset_index().to_csv(out_dir / f"tier_breakdown_{slug}.csv", index=False)

    # readable markdown report
    tier_rows = "\n".join(
        f"| {r.difficulty} | {r.n} | {r.decision_accuracy:.3f} | "
        f"{r.ai_mean_rate:.2f} | {r.human_mean_rate:.2f} |"
        for r in summary.reset_index().itertuples()
    )
    report_path = out_dir / f"benchmark_report_{slug}.md"
    report_path.write_text(
        f"""# Claude Peer-Review Benchmark Report

**Model:** {model}  •  **Papers:** {row['n_papers']}  •  **Run (UTC):** {row['created_at']}

## Agreement with human accept/reject
- Decision agreement: {row['decision_agreement']:.1%}
- Cohen's kappa: {row['cohen_kappa']:.3f}

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): {rho_prob:.3f} (p={p_prob:.3g})
- Spearman rho (AI mean rate vs human mean): {rho_rate:.3f} (p={p_rate:.3g})
- Pearson r (AI mean rate vs human mean): {r_rate:.3f} (p={pr_rate:.3g})

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): {row['human_fleiss_kappa']:.3f}
- Unanimous papers: {row['unanimous_frac']:.1%}
- Mean reviewer-score std: {row['mean_reviewer_std']:.2f}

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
{tier_rows}
""",
        encoding="utf-8",
    )
    print("appended to", metrics_csv, "and wrote", report_path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark Claude as an ICLR 2024 peer reviewer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-papers", type=int, default=3, help="how many papers to review")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id")
    p.add_argument("--seed", type=int, default=42, help="sampling random_state")
    p.add_argument(
        "--concurrency", type=int, default=2, help="max in-flight review requests"
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="papers fetched, reviewed, then discarded per batch; bounds how much "
        "paper text is held at once",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="optional fixed pause after each review, on top of the automatic "
        "rate-limit retries; 0 disables it",
    )
    p.add_argument(
        "--retry-wait",
        type=float,
        default=10.0,
        help="base seconds to wait after a rate-limit error when the server sends "
        "no retry-after header; doubles per consecutive failure, capped at 60s",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=5,
        help="attempts per paper before giving up and skipping it",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="truncate paper text to this many characters to bound cost; 0 = no limit",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent / "outputs",
        help="directory for CSVs and reports",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="optional directory in which to keep converted paper Markdown across "
        "runs; off by default, since writing and re-reading one file per paper "
        "costs more than re-downloading for a single pass",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------- #
    review_df = load_review_5k()
    print(review_df.head(5))
    print(review_df["review_length"].describe())

    paper_df = review_df.drop_duplicates("id").reset_index(drop=True)
    sample = paper_df.sample(
        min(args.n_papers, len(paper_df)), random_state=args.seed
    )

    # ---- resume from checkpoint ------------------------------------------- #
    slug = args.model.replace("/", "_")
    store = ReviewStore(args.out_dir / f"reviews_{slug}.jsonl")
    already_done = store.completed_ids()
    pending = [pid for pid in sample["id"] if pid not in already_done]
    resumed = len(sample) - len(pending)
    if resumed:
        print(f"Resuming: {resumed}/{len(sample)} already in {store.path.name}")
    if not pending:
        print("All sampled papers already reviewed; scoring the existing log.")

    # ---- fetch + review, one batch at a time -------------------------------- #
    if pending:
        require_env("ANTHROPIC_API_KEY")  # pydantic-ai reads this from the env
        rows_by_id = {row["id"]: row for _, row in sample.iterrows()}
        fetcher = PaperFetcher(cache_dir=args.cache_dir)  # login only if needed
        with store:
            written = asyncio.run(
                run_pilot(
                    pending,
                    rows_by_id,
                    fetcher,
                    store,
                    batch_size=max(1, args.batch_size),
                    model=args.model,
                    concurrency=args.concurrency,
                    sleep_between=args.sleep,
                    max_chars=args.max_chars,
                    max_attempts=args.max_attempts,
                    retry_wait=args.retry_wait,
                )
            )
        print(f"\nWrote {written} new reviews to {store.path}")

    # ---- consolidate the checkpoint log ------------------------------------ #
    res_df = store.to_frame()
    if not res_df.empty:
        # Score only the current sample, so --n-papers stays reproducible even
        # when the log carries reviews from a larger earlier run.
        res_df = res_df[res_df["id"].isin(set(sample["id"]))].reset_index(drop=True)
    if res_df.empty:
        print("No papers were reviewed successfully — nothing to score.")
        return 1

    res_df.to_csv(args.out_dir / f"claude_reviews_{slug}.csv", index=False)
    res_df.to_parquet(args.out_dir / f"claude_reviews_{slug}.parquet", index=False)
    print(res_df.head())
    print("n results:", len(res_df))

    # ---- metrics ---------------------------------------------------------- #
    res_df["human_mean_rate"] = res_df["human_rates"].apply(lambda r: sum(r) / len(r))
    res_df["ai_mean_rate"] = res_df["rates"].apply(lambda r: sum(r) / len(r))

    kappa = decision_kappa(res_df["human_decision"], res_df["decision"])
    agree = (res_df["human_decision"] == res_df["decision"]).mean()
    rho, p = safe_corr(
        spearmanr, res_df["acceptance_probability"], res_df["human_mean_rate"]
    )

    print(f"Decision agreement: {agree:.1%}")
    print(f"Cohen's kappa:      {kappa:.3f}")
    print(f"Spearman rho:       {rho:.3f} (p={p:.3g})")

    rho_rate, p_s = safe_corr(
        spearmanr, res_df["ai_mean_rate"], res_df["human_mean_rate"]
    )
    r_rate, p_p = safe_corr(
        pearsonr, res_df["ai_mean_rate"], res_df["human_mean_rate"]
    )
    print(f"Spearman rho (AI rate vs human rate): {rho_rate:.3f} (p={p_s:.3g})")
    print(f"Pearson  r  (AI rate vs human rate):  {r_rate:.3f} (p={p_p:.3g})")

    if np.isnan([kappa, rho, rho_rate, r_rate]).any():
        print(
            f"\nNote: some statistics are undefined at n={len(res_df)} "
            "(single class, or no variance to correlate). Increase --n-papers."
        )

    # ---- human ceiling ---------------------------------------------------- #
    h_kappa, unanimous, rates_mat = human_upper_bound(paper_df)
    print(f"Human Fleiss' kappa (4 reviewers): {h_kappa:.3f}")
    print(f"Unanimous papers:                  {unanimous.mean():.1%}")
    print(f"Mean std of reviewer scores:       {rates_mat.std(axis=1).mean():.2f}")

    # ---- performance by difficulty tier ----------------------------------- #
    q20, q80 = res_df["human_mean_rate"].quantile([0.2, 0.8])
    res_df["difficulty"] = res_df["human_mean_rate"].apply(
        lambda x: difficulty_tier(x, q20, q80)
    )
    res_df["correct"] = res_df["decision"] == res_df["human_decision"]

    summary = (
        res_df.groupby("difficulty")
        .agg(
            n=("correct", "size"),
            decision_accuracy=("correct", "mean"),
            ai_mean_rate=("ai_mean_rate", "mean"),
            human_mean_rate=("human_mean_rate", "mean"),
        )
        .round(3)
    )
    print(summary)

    # ---- qualitative + reports -------------------------------------------- #
    res_df["human_rate_std"] = res_df["human_rates"].apply(lambda r: float(np.std(r)))
    print_qualitative(res_df, review_df)

    write_reports(
        res_df,
        summary,
        model=args.model,
        agree=float(agree),
        kappa=float(kappa),
        human_kappa=float(h_kappa),
        unanimous=unanimous,
        rates_mat=rates_mat,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
