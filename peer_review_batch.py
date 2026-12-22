# -*- coding: utf-8 -*-
"""Full-scale batch runner for the Claude peer-review benchmark.

A hardened companion to `peer_review_2.py`, built for the whole Review-5K
training split (2715 papers with exactly 4 human reviews) rather than a
handful. `peer_review_2.py` is imported, never modified — the dataset loader,
the review schema, the checkpoint store, and every metric/report function are
reused from it so there is exactly one prompt and one parser.

What this module adds over the original
---------------------------------------
* **OpenReview re-authentication.** The api2 token expires after ~1 hour and the
  client has no refresh path, so on a ~10-hour run every fetch past the first
  hour fails. `ReAuthPaperFetcher` re-authenticates proactively (on age) and
  reactively (on error), and logs the real exception text so a 401 is visible.
* **A status ledger.** `outputs/paper_status_<model>.csv` records
  `reviewed_by_claude` as REVIEWED or FAILED for every paper, plus a reason.
  Nothing is lost silently, and a run resumes from it.
* **The Batch API.** Reviews go through `client.messages.batches`, which is 50%
  cheaper and sidesteps per-request rate limiting entirely.
* **Structured outputs.** The response is constrained to the `ReviewOutput`
  JSON schema, so the model cannot return unparseable JSON. This removes the
  original's retry-on-validation-failure path, which resent the entire paper
  (~20k tokens) on every retry.
* **Reference trimming.** Paper text is cut at the bibliography, roughly halving
  input tokens.
* **A run lock.** Only one instance may run per model slug.
* **A separate fetch phase.** `--mode fetch` downloads every paper to the cache
  and stops. See below.

Cost: a full run is ~$18 on Haiku 4.5, against ~$65 for the original.

Fetch and review are separate phases
------------------------------------
OpenReview rate-limits PDF downloads to roughly **26 per hour per account**,
which is three orders of magnitude slower than the Batch API. Interleaving the
two — fetch 500, review 500, fetch 500 — means the Anthropic side sits idle for
days while the OpenReview side crawls, and a crash anywhere in that pipeline
loses the download progress that was the expensive part.

So the two are split:

    # phase 1 — days, restartable, no Anthropic spend
    python peer_review_batch.py --n-papers 2715 --mode fetch

    # phase 2 — hours, touches only the cache
    python peer_review_batch.py --n-papers 2715 --cache-only

Phase 1 self-throttles to `--fetch-rate` requests/hour, sleeps until the
server's own `resetTime` when it is rate-limited anyway, writes each paper to
`--cache-dir` atomically, and records permanent failures (404s) in
`outputs/fetch_status.csv` so they are not retried forever. It is resumable:
kill it and rerun it, and it picks up from what is on disk. Phase 2 with
`--cache-only` never opens an OpenReview connection, so the two can also run
concurrently — phase 2 reviews whatever phase 1 has already landed.

Concurrency warning
-------------------
The lock only guards *this* script. `peer_review_2.py` is deliberately
untouched and has no lock, and both share `outputs/reviews_<model>.jsonl`.
Do not run the two against the same `--model` at the same time.

Usage
-----
    python peer_review_batch.py --n-papers 5              # batch mode (default)
    python peer_review_batch.py --n-papers 3 --mode live  # quick pilot
    python peer_review_batch.py --n-papers 2715 --mode fetch   # download only
    python peer_review_batch.py --n-papers 2715 --cache-only   # review only

Credentials are read exactly as in `peer_review_2.py` (HF_TOKEN,
OPENREVIEW_USERNAME, OPENREVIEW_PASSWORD, ANTHROPIC_API_KEY). `--mode fetch`
needs only the OpenReview pair; `--cache-only` needs only ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import anthropic
import numpy as np
import openreview
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from pydantic import ValidationError
from requests.adapters import HTTPAdapter
from scipy.stats import pearsonr, spearmanr
from urllib3.util.retry import Retry

# Everything below is reused as-is; peer_review_2.py is never modified. Its
# module level only defines constants/classes and loads .env, so importing it
# is side-effect-free (main() sits behind an __main__ guard).
from peer_review_2 import (
    DEFAULT_MODEL,
    ICLR_SYSTEM_PROMPT,
    PaperFetcher,
    ReviewOutput,
    ReviewStore,
    _json_default,
    decision_kappa,
    difficulty_tier,
    human_upper_bound,
    load_review_5k,
    print_qualitative,
    require_env,
    safe_corr,
    write_reports,
)

REVIEWED = "REVIEWED"
FETCHED = "FETCHED"
FAILED = "FAILED"

# Retry policy for direct API calls. The original capped the honoured
# `retry-after` at 60s and discarded anything longer in favour of a much
# shorter backoff, which burned all attempts in ~2 minutes under sustained
# limiting. 300s means a long server-requested wait is actually respected.
RETRYABLE_STATUS = {429, 500, 502, 503, 529}
MAX_BACKOFF_SECONDS = 300.0

# Rough per-MTok prices for the cost estimate only (Haiku 4.5 defaults).
# Batch requests bill at 50%.
_PRICE_IN, _PRICE_OUT = 1.0, 5.0


def _utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def chunked(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def humanize(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


# --------------------------------------------------------------------------- #
# OpenReview rate limiting
# --------------------------------------------------------------------------- #
# OpenReview caps PDF downloads at roughly 26/hour per account and answers a
# 429 with a JSON body naming the exact reset instant:
#
#   {'name': 'RateLimitError', 'message': 'Too many requests: ...',
#    'status': 429, 'details': {'limit': 26, 'resetTime': '...Z', ...}}
#
# openreview.api.OpenReviewClient stringifies that dict into an
# OpenReviewException, so both patterns below are matched against `str(exc)`
# rather than a parsed object.
_RATE_LIMIT_MARKERS = ("ratelimiterror", "too many requests", "429")
_RESET_TIME_RE = re.compile(r"['\"]resetTime['\"]\s*:\s*['\"]([^'\"]+)['\"]")
_TRY_AGAIN_RE = re.compile(
    r"try again in\s*(?:(\d+)\s*minutes?)?(?:\s*and\s*)?(?:(\d+)\s*seconds?)?",
    re.IGNORECASE,
)

# Never trust a server-sent delay longer than this; a malformed clock or a
# multi-day ban should surface as an error, not as a silent week-long sleep.
MAX_RATE_LIMIT_WAIT = 2 * 3600.0


def is_rate_limited(error_text: str) -> bool:
    lowered = error_text.lower()
    return any(marker in lowered for marker in _RATE_LIMIT_MARKERS)


def rate_limit_wait(error_text: str) -> Optional[float]:
    """Seconds to wait before retrying, read out of a 429 body.

    Prefers the absolute `resetTime` over the prose countdown: the countdown is
    rendered when the response is built, so it is already stale by the time a
    retry happens, whereas the timestamp stays correct.
    """
    match = _RESET_TIME_RE.search(error_text)
    if match:
        raw = match.group(1).replace("Z", "+00:00")
        try:
            reset = datetime.datetime.fromisoformat(raw)
        except ValueError:
            reset = None
        if reset is not None:
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=datetime.timezone.utc)
            delta = (reset - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
            if 0 < delta <= MAX_RATE_LIMIT_WAIT:
                return delta + 5.0  # clear the boundary rather than race it

    match = _TRY_AGAIN_RE.search(error_text)
    if match and any(match.groups()):
        minutes = int(match.group(1) or 0)
        seconds = int(match.group(2) or 0)
        total = minutes * 60 + seconds
        if 0 < total <= MAX_RATE_LIMIT_WAIT:
            return total + 5.0
    return None


def sleep_verbose(seconds: float, why: str, tick: float = 300.0) -> None:
    """Sleep, printing a countdown, so a long wait never looks like a hang."""
    deadline = time.monotonic() + seconds
    print(f"  waiting {humanize(seconds)} ({why})")
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(tick, remaining))
        remaining = deadline - time.monotonic()
        if remaining > tick / 2:
            print(f"    {humanize(remaining)} left")


class RateLimiter:
    """Spread requests evenly instead of sprinting into a 429.

    OpenReview's limit is a rolling window, so bursting N requests and then
    blocking for an hour delivers the same throughput as pacing them — but
    pacing keeps a little headroom in the window, which means a transient
    failure can be retried immediately instead of waiting out a lockout.
    """

    def __init__(self, per_hour: float):
        self.per_hour = per_hour
        self._min_interval = 3600.0 / per_hour if per_hour > 0 else 0.0
        self._next_ok = 0.0

    def acquire(self) -> None:
        """Block until the next request is allowed, then reserve that slot."""
        now = time.monotonic()
        if now < self._next_ok:
            sleep_verbose(self._next_ok - now, f"pacing to {self.per_hour:g}/hour")
            now = time.monotonic()
        self._next_ok = now + self._min_interval

    def hold(self, seconds: float) -> None:
        """Push the next allowed request out, e.g. after a server-sent reset."""
        self._next_ok = max(self._next_ok, time.monotonic() + seconds)


def harden_session(client: Any) -> None:
    """Stop urllib3 from silently sleeping through a 429 inside `get_pdf`.

    The client mounts `Retry(status_forcelist=[500, 502, 503, 504],
    respect_retry_after_header=True)`. 429 is not in that list, but it *is* in
    urllib3's `RETRY_AFTER_STATUS_CODES`, so any 429 carrying a Retry-After is
    retried anyway — sleeping the server's full delay (up to an hour) inside
    the call, three times over, with no progress output and no chance to
    checkpoint. Dropping that behaviour lets the 429 reach us as an exception
    so `RateLimiter` can wait deliberately and visibly.
    """
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        respect_retry_after_header=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    client.session.mount("https://", adapter)
    client.session.mount("http://", adapter)


# --------------------------------------------------------------------------- #
# Structured outputs
# --------------------------------------------------------------------------- #
# Keywords the structured-outputs API rejects. Pydantic emits several of them
# for ReviewOutput (minimum/maximum on acceptance_probability, minItems/maxItems
# on rates), so they are stripped from the wire schema and re-applied
# client-side by ReviewOutput.model_validate_json().
_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "format",
    }
)


def sanitize_schema(node: Any) -> Any:
    """Make a pydantic JSON schema acceptable to `output_config.format`.

    Drops unsupported validation keywords and marks every object closed, which
    the API requires. Constraints are not lost — they are still enforced when
    the response is validated back through `ReviewOutput`.
    """
    if isinstance(node, list):
        return [sanitize_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: sanitize_schema(v) for k, v in node.items() if k not in _UNSUPPORTED_SCHEMA_KEYS}
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


REVIEW_SCHEMA = sanitize_schema(ReviewOutput.model_json_schema())


def build_request_params(paper_text: str, model: str, max_output_tokens: int) -> dict:
    """The single request shape used by both batch and live mode."""
    return {
        "model": model,
        "max_tokens": max_output_tokens,
        "system": ICLR_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": f"Full paper text:\n\n{paper_text}"}],
        "output_config": {"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}},
    }


def parse_review(message: Any) -> ReviewOutput:
    """Validate a model response into a ReviewOutput.

    Structured outputs guarantee the text block is schema-valid JSON, so this
    should not fail; when it does, the paper is recorded FAILED rather than
    retried with the whole paper resent.
    """
    text = "".join(block.text for block in message.content if block.type == "text")
    if not text.strip():
        raise ValueError("model returned no text content")
    return ReviewOutput.model_validate_json(text)


# --------------------------------------------------------------------------- #
# Paper text trimming
# --------------------------------------------------------------------------- #
# ICLR papers put the bibliography before any appendix, so cutting at the last
# References/Bibliography heading drops both. Measured over the cached sample:
# ~49% fewer input characters, mean ~20k -> ~10.3k tokens per paper.
_REFS_RE = re.compile(r"^#{0,4}\s*(references|bibliography)\b", re.IGNORECASE | re.MULTILINE)

# Never cut below this fraction of the document — guards against a stray
# "References" heading appearing early (e.g. in a related-work discussion).
TRIM_FLOOR = 0.4


def trim_paper(text: str, *, enabled: bool = True, max_chars: int = 0) -> str:
    """Drop the bibliography and everything after it, then apply any hard cap."""
    if enabled and text:
        matches = list(_REFS_RE.finditer(text))
        if matches:
            cut = max(matches[-1].start(), int(len(text) * TRIM_FLOOR))
            text = text[:cut]
    if max_chars > 0:
        text = text[:max_chars]
    return text


# --------------------------------------------------------------------------- #
# Run lock
# --------------------------------------------------------------------------- #
class RunLock:
    """Refuse to start when another instance is already running this model.

    `ReviewStore`'s asyncio.Lock only serialises coroutines inside one process,
    so two shells running the same model both append to the same JSONL and the
    duplicated rows double-count in the metrics. An O_EXCL lock file is the
    cross-process equivalent.
    """

    def __init__(self, path: Path):
        self.path = path
        self._fd: Optional[int] = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            sys.exit(
                f"Another run already holds {self.path}.\n"
                f"Wait for it to finish, or delete that file if the previous run was killed."
            )
        os.write(self._fd, f"pid={os.getpid()} started={_utcnow()}\n".encode())
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self.path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Status ledger
# --------------------------------------------------------------------------- #
class StatusLedger:
    """Append-only record of which papers reached a terminal state, and which failed.

    Append-only so an interrupted run keeps everything already decided; the file
    is compacted to one row per paper at the end. Writes are fsynced, and
    `mark()` contains no awaits, so it is also safe to call from coroutines —
    nothing can interleave with it on a single-threaded event loop.

    `status_column`/`ok_value` exist because the review phase and the fetch
    phase keep separate ledgers with identical mechanics but different
    vocabularies (`reviewed_by_claude`=REVIEWED vs `fetched`=FETCHED). Keeping
    one class means the fsync/compaction/resume logic has exactly one
    implementation.
    """

    def __init__(
        self,
        path: Path,
        *,
        status_column: str = "reviewed_by_claude",
        ok_value: str = REVIEWED,
    ):
        self.path = path
        self.status_column = status_column
        self.ok_value = ok_value
        self.fields = ("id", status_column, "reason", "updated_at")
        self._fh = None
        self._writer = None
        self.status: dict[str, tuple[str, str]] = {}

    def _load(self) -> None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        df = pd.read_csv(self.path, dtype=str).fillna("")
        df = df.drop_duplicates("id", keep="last")
        self.status = dict(
            zip(df["id"], zip(df[self.status_column], df["reason"]))
        )

    def __enter__(self) -> "StatusLedger":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._load()
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        if is_new:
            self._writer.writerow(self.fields)
            self._fh.flush()
        return self

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None

    def mark(self, paper_id: str, status: str, reason: str = "") -> None:
        assert self._writer is not None, "use StatusLedger as a context manager"
        self._writer.writerow([paper_id, status, reason, _utcnow()])
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.status[paper_id] = (status, reason)

    def is_done(self, paper_id: str) -> bool:
        return self.status.get(paper_id, ("", ""))[0] == self.ok_value

    def reason_for(self, paper_id: str) -> str:
        return self.status.get(paper_id, ("", ""))[1]

    def seed(self, paper_ids: Iterable[str], reason: str) -> int:
        """Adopt work an earlier run (or peer_review_2.py) already produced."""
        seeded = 0
        for paper_id in paper_ids:
            if paper_id not in self.status:
                self.mark(paper_id, self.ok_value, reason)
                seeded += 1
        return seeded

    def compact(self) -> pd.DataFrame:
        """Collapse the append log to one row per paper (last write wins)."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return pd.DataFrame(columns=list(self.fields))
        df = pd.read_csv(self.path, dtype=str).fillna("")
        df = df.drop_duplicates("id", keep="last").reset_index(drop=True)
        df.to_csv(self.path, index=False)
        return df


# --------------------------------------------------------------------------- #
# Submitted-batch log
# --------------------------------------------------------------------------- #
class BatchLog:
    """Remembers submitted batches so an interrupted run never resubmits one.

    Resubmitting is not merely wasteful — it pays for the same 500 papers
    twice. Every batch id is recorded *before* polling begins, and a rerun
    collects anything still marked uncollected instead of submitting again.
    """

    def __init__(self, path: Path):
        self.path = path

    def _records(self) -> dict[str, dict]:
        latest: dict[str, dict] = {}
        if not self.path.exists():
            return latest
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from a hard kill
                latest[rec["batch_id"]] = rec
        return latest

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def record(self, batch_id: str, paper_ids: list[str]) -> None:
        self._append(
            {
                "batch_id": batch_id,
                "paper_ids": paper_ids,
                "submitted_at": _utcnow(),
                "collected": False,
            }
        )

    def mark_collected(self, batch_id: str) -> None:
        rec = self._records().get(batch_id, {"batch_id": batch_id, "paper_ids": []})
        rec["collected"] = True
        rec["collected_at"] = _utcnow()
        self._append(rec)

    def uncollected(self) -> list[dict]:
        return [r for r in self._records().values() if not r.get("collected")]


# --------------------------------------------------------------------------- #
# Paper fetching with re-authentication
# --------------------------------------------------------------------------- #
class ReAuthPaperFetcher(PaperFetcher):
    """PaperFetcher that survives OpenReview token expiry.

    The api2 client mints a token that expires after roughly an hour and never
    refreshes it, and every failure — including a 401 — surfaces as a bare
    `OpenReviewException`. The base class therefore treats expiry as a transient
    network error: three quick retries, give up, move on. On a multi-hour run
    that silently drops every paper after the first hour.

    Subclassed rather than patched so `peer_review_2.py` stays untouched;
    `fetch_batch` on the base class calls `self.fetch`, so it picks this up.
    """

    _REAUTH_AFTER = 40 * 60  # refresh well before the ~1h expiry

    # A rate-limit wait is not a failed attempt — the request never reached the
    # PDF. It gets its own budget so a paper unlucky enough to land on a window
    # boundary is not written off, while a permanent 429 still terminates.
    _MAX_RATE_LIMIT_WAITS = 6

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        limiter: Optional[RateLimiter] = None,
        cache_only: bool = False,
    ):
        self.cache_only = cache_only
        self.limiter = limiter
        self.last_error: Optional[str] = None
        if cache_only:
            # Skip PaperFetcher.__init__ entirely: it logs in to OpenReview,
            # and the whole point of cache-only is to need no credentials and
            # to make an accidental network fetch impossible rather than
            # merely unlikely.
            self._md = None
            self._client = None
            self.cache_dir = cache_dir
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            super().__init__(cache_dir=cache_dir)
            harden_session(self._client)
        self._authed_at = time.monotonic()

    def _reauth(self) -> None:
        """Rebuild the client — simpler and more reliable than reusing login_user."""
        self._client = openreview.api.OpenReviewClient(
            baseurl="https://api2.openreview.net",
            username=require_env("OPENREVIEW_USERNAME"),
            password=require_env("OPENREVIEW_PASSWORD"),
        )
        harden_session(self._client)
        self._authed_at = time.monotonic()

    def _try_reauth(self, why: str) -> None:
        print(f"  re-authenticating with OpenReview ({why})")
        try:
            self._reauth()
        except Exception as e:
            print(f"  re-auth FAILED: {type(e).__name__}: {e}")

    def _write_cache(self, cached: Path, text: str) -> None:
        """Write via a temp file so a kill can never leave a half-written paper.

        `write_text` truncates first, so an interrupt mid-write leaves a short
        file that every later run happily treats as a complete cache hit. Over a
        multi-day fetch that is a near-certainty rather than a corner case.
        """
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, cached)

    def fetch(self, paper_id: str, retries: int = 3) -> Optional[str]:
        cached = self._cache_path(paper_id)
        if cached is not None and cached.exists():
            self.last_error = None
            return cached.read_text(encoding="utf-8")

        if self.cache_only:
            self.last_error = "not in cache (--cache-only)"
            return None

        self.last_error = None
        attempt = 0
        rate_limit_waits = 0
        while attempt < retries:
            age = time.monotonic() - self._authed_at
            if age > self._REAUTH_AFTER:
                self._try_reauth(f"session {age / 60:.0f} min old")

            if self.limiter is not None:
                self.limiter.acquire()

            try:
                pdf_content = self._client.get_pdf(id=paper_id)
                result = self._md.convert_stream(BytesIO(pdf_content), file_extension=".pdf")
                text = result.text_content
                if not text or not text.strip():
                    # A PDF that converts to nothing (pure scan, broken file) is
                    # a permanent failure; caching it would poison every rerun.
                    self.last_error = "conversion produced no text"
                    print(f"  {paper_id}: {self.last_error}")
                    return None
                if cached is not None:
                    self._write_cache(cached, text)
                return text
            except Exception as e:
                # Log the message, not just the class name: every OpenReview
                # failure is an OpenReviewException, so the class name alone
                # cannot distinguish an expired token from a missing PDF.
                self.last_error = f"{type(e).__name__}: {e}"

            if is_rate_limited(self.last_error):
                if rate_limit_waits >= self._MAX_RATE_LIMIT_WAITS:
                    print(f"  {paper_id}: still rate-limited after "
                          f"{rate_limit_waits} waits; giving up for now")
                    return None
                rate_limit_waits += 1
                wait = rate_limit_wait(self.last_error)
                if wait is None:
                    # 429 with no parseable reset: assume a full window.
                    wait = 3600.0
                    why = "rate limited, no reset time given"
                else:
                    why = "rate limited, until server reset"
                if self.limiter is not None:
                    self.limiter.hold(wait)
                sleep_verbose(wait, why)
                continue  # deliberately not an attempt

            attempt += 1
            print(f"  attempt {attempt}/{retries} for {paper_id}: {self.last_error[:200]}")
            if attempt < retries:
                self._try_reauth("after fetch error")
                time.sleep(2 * attempt)
        print(f"  giving up on {paper_id}")
        return None


def _fetch_reason(error: Optional[str]) -> str:
    """Classify a fetch failure for the ledger."""
    if not error:
        return "fetch_failed"
    lowered = error.lower()
    if "not in cache" in lowered:
        return "not_cached"
    if is_rate_limited(lowered):
        return "fetch_rate_limited"
    if any(token in lowered for token in ("401", "unauthorized", "token", "credential", "forbidden")):
        return "fetch_auth"
    if "404" in lowered or "notfound" in lowered or "not found" in lowered:
        return "fetch_not_found"
    if "no text" in lowered:
        return "fetch_empty_pdf"
    return "fetch_failed"


# Failures that will still be failures on the next run. Everything else — a
# rate limit, an expired token, a dropped connection — is worth another go, so
# the fetch phase retries it rather than burning the paper.
_PERMANENT_FETCH_REASONS = frozenset({"fetch_not_found", "fetch_empty_pdf"})


def fetch_chunk(
    fetcher: ReAuthPaperFetcher,
    paper_ids: list[str],
    ledger: StatusLedger,
    *,
    trim: bool,
    max_chars: int,
) -> dict[str, str]:
    """Fetch, convert and trim one chunk; record fetch failures in the ledger."""
    texts: dict[str, str] = {}
    for i, paper_id in enumerate(paper_ids, 1):
        text = fetcher.fetch(paper_id)
        if text is None:
            ledger.mark(paper_id, FAILED, _fetch_reason(fetcher.last_error))
            continue
        texts[paper_id] = trim_paper(text, enabled=trim, max_chars=max_chars)
        if i % 50 == 0 or i == len(paper_ids):
            print(f"  fetched {i}/{len(paper_ids)}")
    return texts


# --------------------------------------------------------------------------- #
# Fetch mode
# --------------------------------------------------------------------------- #
def run_fetch_mode(
    paper_ids: list[str],
    fetcher: ReAuthPaperFetcher,
    fetch_ledger: StatusLedger,
    args: argparse.Namespace,
) -> tuple[int, int]:
    """Download every paper into the cache and stop. No Anthropic calls.

    Papers already on disk are skipped without a request, so a rerun costs
    nothing for work already done — which is what makes a multi-day download
    survivable. The loop is deliberately serial: the limit is per account, so
    concurrency buys nothing and only makes the 429 handling racy.
    """
    pending = []
    already = 0
    skipped: Counter = Counter()
    for paper_id in paper_ids:
        cached = fetcher._cache_path(paper_id)
        if cached is not None and cached.exists():
            already += 1
            continue
        reason = fetch_ledger.reason_for(paper_id)
        if reason in _PERMANENT_FETCH_REASONS:
            skipped[reason] += 1
            continue
        pending.append(paper_id)

    print(f"\n{already} already cached, {len(pending)} to download")
    for reason, n in skipped.most_common():
        print(f"  skipping {n} previously marked {reason} (delete their rows to retry)")
    if not pending:
        print("Cache is complete for this sample.")
        return 0, 0

    eta = len(pending) * 3600.0 / args.fetch_rate
    print(
        f"  at {args.fetch_rate:g} requests/hour this is ~{humanize(eta)} "
        f"of wall clock. Safe to interrupt and rerun: progress is on disk."
    )

    fetched = failed = 0
    started = time.monotonic()
    for i, paper_id in enumerate(pending, 1):
        text = fetcher.fetch(paper_id)
        if text is None:
            reason = _fetch_reason(fetcher.last_error)
            fetch_ledger.mark(paper_id, FAILED, reason)
            failed += 1
            print(f"[{i}/{len(pending)}] {paper_id} FAILED ({reason})")
            continue
        fetch_ledger.mark(paper_id, FETCHED)
        fetched += 1
        elapsed = time.monotonic() - started
        remaining = (elapsed / i) * (len(pending) - i)
        print(
            f"[{i}/{len(pending)}] cached {paper_id} "
            f"({len(text) // 1000}k chars, ~{humanize(remaining)} left)"
        )
    return fetched, failed


# --------------------------------------------------------------------------- #
# Recording results
# --------------------------------------------------------------------------- #
def append_review(store: ReviewStore, record: dict) -> None:
    """Synchronous twin of `ReviewStore.append`.

    The imported `append` is a coroutine, but batch mode has no event loop.
    Writing through the store's open handle keeps a single JSONL shared with
    `peer_review_2.py` rather than forking the checkpoint format. Safe from
    coroutines too: no awaits, so nothing can interleave.
    """
    line = json.dumps(record, default=_json_default, ensure_ascii=False)
    store._fh.write(line + "\n")
    store._fh.flush()
    os.fsync(store._fh.fileno())


def record_review(
    store: ReviewStore,
    ledger: StatusLedger,
    paper_id: str,
    review: ReviewOutput,
    row: Any,
    model: str,
) -> None:
    record = review.model_dump()
    record.update(
        id=paper_id,
        model=model,
        human_decision=bool(row["decision"]),
        human_rates=row["rates"],
        reviewed_at=_utcnow(),
    )
    append_review(store, record)
    ledger.mark(paper_id, REVIEWED)


# --------------------------------------------------------------------------- #
# Batch mode
# --------------------------------------------------------------------------- #
_CUSTOM_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def poll_batch(client: anthropic.Anthropic, batch_id: str, interval: float) -> Any:
    """Block until the batch reports `ended`."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            return batch
        counts = batch.request_counts
        done = counts.succeeded + counts.errored + counts.canceled + counts.expired
        print(
            f"  batch {batch_id}: {batch.processing_status} "
            f"({done} done / {counts.processing} processing)"
        )
        time.sleep(interval)


def collect_batch(
    client: anthropic.Anthropic,
    record: dict,
    store: ReviewStore,
    ledger: StatusLedger,
    batch_log: BatchLog,
    rows_by_id: dict,
    model: str,
    poll_interval: float,
) -> tuple[int, int]:
    """Drain one batch into the review store and the ledger."""
    batch_id = record["batch_id"]
    poll_batch(client, batch_id, poll_interval)

    written = failed = 0
    seen: set[str] = set()
    for result in client.messages.batches.results(batch_id):
        paper_id = result.custom_id
        seen.add(paper_id)
        outcome = result.result.type

        if outcome != "succeeded":
            reason = (
                f"api_error:{getattr(result.result.error, 'type', 'unknown')}"
                if outcome == "errored"
                else f"batch_{outcome}"
            )
            ledger.mark(paper_id, FAILED, reason)
            failed += 1
            continue

        try:
            review = parse_review(result.result.message)
        except (ValidationError, ValueError) as e:
            ledger.mark(paper_id, FAILED, "schema_violation")
            print(f"  {paper_id}: schema violation: {str(e)[:150]}")
            failed += 1
            continue

        row = rows_by_id.get(paper_id)
        if row is None:
            # Only possible if the dataset filter changed between runs.
            ledger.mark(paper_id, FAILED, "not_in_dataset")
            failed += 1
            continue

        record_review(store, ledger, paper_id, review, row, model)
        written += 1

    # A request that produced no result at all still needs a ledger row,
    # otherwise it would look untouched rather than failed.
    for paper_id in record.get("paper_ids", []):
        if paper_id not in seen:
            ledger.mark(paper_id, FAILED, "no_result")
            failed += 1

    batch_log.mark_collected(batch_id)
    print(f"  batch {batch_id}: {written} reviewed, {failed} failed")
    return written, failed


def submit_with_retry(
    client: anthropic.Anthropic, requests: list, max_attempts: int, base_wait: float
) -> Any:
    """Create a batch, retrying transient API failures."""
    for attempt in range(max_attempts):
        try:
            return client.messages.batches.create(requests=requests)
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            error, wait = e, None
        except anthropic.APIStatusError as e:
            if e.status_code not in RETRYABLE_STATUS:
                raise
            error, wait = e, retry_after_seconds(getattr(e.response, "headers", None))
        if attempt == max_attempts - 1:
            raise error
        if wait is None:
            wait = min(base_wait * (2**attempt), MAX_BACKOFF_SECONDS)
        wait += random.uniform(0, 1)
        print(f"  batch submit failed ({type(error).__name__}); retrying in {wait:.1f}s")
        time.sleep(wait)
    raise AssertionError("unreachable")


def run_batch_mode(
    pending: list[str],
    rows_by_id: dict,
    fetcher: ReAuthPaperFetcher,
    store: ReviewStore,
    ledger: StatusLedger,
    batch_log: BatchLog,
    client: anthropic.Anthropic,
    args: argparse.Namespace,
) -> int:
    written = 0

    # Collect anything a previous run submitted but never drained, before
    # spending money on new submissions.
    leftovers = batch_log.uncollected()
    if leftovers:
        print(f"\nResuming {len(leftovers)} uncollected batch(es) from a previous run")
        for record in leftovers:
            got, _ = collect_batch(
                client, record, store, ledger, batch_log, rows_by_id,
                args.model, args.poll_interval,
            )
            written += got

    remaining = [pid for pid in pending if not ledger.is_done(pid)]
    if not remaining:
        return written

    chunks = list(chunked(remaining, args.batch_size))
    for chunk_no, chunk in enumerate(chunks, 1):
        print(f"\n-- chunk {chunk_no}/{len(chunks)}: fetching {len(chunk)} papers")
        texts = fetch_chunk(
            fetcher, chunk, ledger, trim=not args.no_trim, max_chars=args.max_chars
        )
        if not texts:
            print("  nothing fetched; skipping this chunk")
            continue

        requests = []
        for paper_id, text in texts.items():
            if not _CUSTOM_ID_RE.fullmatch(paper_id):
                ledger.mark(paper_id, FAILED, "bad_custom_id")
                continue
            requests.append(
                Request(
                    custom_id=paper_id,
                    params=MessageCreateParamsNonStreaming(
                        **build_request_params(text, args.model, args.max_output_tokens)
                    ),
                )
            )
        texts.clear()  # release paper text before the batch runs
        if not requests:
            continue

        submitted_ids = [r["custom_id"] for r in requests]
        chars = sum(len(r["params"]["messages"][0]["content"]) for r in requests)
        print(f"  submitting {len(requests)} requests (~{chars // 4000}k input tokens)")
        batch = submit_with_retry(client, requests, args.max_attempts, args.retry_wait)
        requests.clear()

        # Record before polling: a crash between submit and collect must not
        # cause a resubmission of work that has already been paid for.
        batch_log.record(batch.id, submitted_ids)
        print(f"  submitted batch {batch.id}")

        got, _ = collect_batch(
            client,
            {"batch_id": batch.id, "paper_ids": submitted_ids},
            store, ledger, batch_log, rows_by_id, args.model, args.poll_interval,
        )
        written += got

    return written


# --------------------------------------------------------------------------- #
# Live mode
# --------------------------------------------------------------------------- #
def retry_after_seconds(headers: Optional[Any]) -> Optional[float]:
    """Read the server's requested delay, preferring the millisecond header."""
    if not headers:
        return None
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw = headers.get(name)
        if raw is None:
            continue
        try:
            seconds = float(raw) / scale
        except (TypeError, ValueError):
            continue  # retry-after may be an HTTP date
        if 0 < seconds <= MAX_BACKOFF_SECONDS:
            return seconds
    return None


def classify_api_error(error: BaseException) -> str:
    if isinstance(error, anthropic.APIStatusError):
        return f"api_error:{error.status_code}"
    if isinstance(error, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return f"connection_error:{type(error).__name__}"
    return f"error:{type(error).__name__}"


async def call_with_backoff(
    client: anthropic.AsyncAnthropic,
    params: dict,
    paper_id: str,
    max_attempts: int,
    base_wait: float,
) -> Any:
    """Call the model, retrying rate limits *and* connection failures.

    The original only retried `ModelHTTPError`, so a read timeout or connection
    reset dropped the paper outright.
    """
    for attempt in range(max_attempts):
        try:
            return await client.messages.create(**params)
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            error, wait = e, None
        except anthropic.APIStatusError as e:
            if e.status_code not in RETRYABLE_STATUS:
                raise
            error, wait = e, retry_after_seconds(getattr(e.response, "headers", None))
        if attempt == max_attempts - 1:
            raise error
        if wait is None:
            wait = min(base_wait * (2**attempt), MAX_BACKOFF_SECONDS)
        wait += random.uniform(0, 1)
        print(f"  {paper_id}: {type(error).__name__}, retrying in {wait:.1f}s")
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def run_live_mode(
    pending: list[str],
    rows_by_id: dict,
    fetcher: ReAuthPaperFetcher,
    store: ReviewStore,
    ledger: StatusLedger,
    args: argparse.Namespace,
) -> int:
    """Per-paper calls — for pilots where waiting on a batch is impractical."""
    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(args.concurrency)
    total = len(pending)
    written = 0
    finished = 0

    async def review_one(paper_id: str, text: str) -> None:
        nonlocal written, finished
        async with sem:
            params = build_request_params(text, args.model, args.max_output_tokens)
            try:
                message = await call_with_backoff(
                    client, params, paper_id, args.max_attempts, args.retry_wait
                )
            except Exception as e:
                ledger.mark(paper_id, FAILED, classify_api_error(e))
                finished += 1
                print(f"[{finished}/{total}] {paper_id} FAILED: {e}")
                return
            try:
                review = parse_review(message)
            except (ValidationError, ValueError) as e:
                ledger.mark(paper_id, FAILED, "schema_violation")
                finished += 1
                print(f"[{finished}/{total}] {paper_id} schema violation: {str(e)[:150]}")
                return

        record_review(store, ledger, paper_id, review, rows_by_id[paper_id], args.model)
        written += 1
        finished += 1
        print(f"[{finished}/{total}] saved {paper_id}")

    try:
        for chunk in chunked(pending, args.batch_size):
            texts = fetch_chunk(
                fetcher, chunk, ledger, trim=not args.no_trim, max_chars=args.max_chars
            )
            await asyncio.gather(*[review_one(pid, t) for pid, t in texts.items()])
            texts.clear()
    finally:
        await client.close()
    return written


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_ledger_summary(
    ledger_df: pd.DataFrame, expected: int, *, column: str = "reviewed_by_claude",
    ok_value: str = REVIEWED,
) -> None:
    if ledger_df.empty:
        print("\nLedger is empty.")
        return
    counts = Counter(ledger_df[column])
    print("\n" + "=" * 60)
    print(f"Ledger summary ({column})")
    print("=" * 60)
    print(f"  {ok_value}: {counts.get(ok_value, 0)}")
    print(f"  {FAILED}:   {counts.get(FAILED, 0)}")
    missing = expected - len(ledger_df)
    if missing > 0:
        print(f"  not attempted: {missing}")

    failures = ledger_df[ledger_df[column] == FAILED]
    if not failures.empty:
        print("\n  failure reasons:")
        for reason, n in Counter(failures["reason"]).most_common():
            print(f"    {n:5d}  {reason or '(unspecified)'}")
        retried = [r for r in failures["reason"].unique() if r not in _PERMANENT_FETCH_REASONS]
        if retried:
            print("\n  All but the permanent ones are retried on the next run.")


def estimate_cost(n_papers: int, mean_chars: float, batch_mode: bool) -> None:
    in_tok = n_papers * mean_chars / 4
    out_tok = n_papers * 600
    factor = 0.5 if batch_mode else 1.0
    cost = (in_tok / 1e6 * _PRICE_IN + out_tok / 1e6 * _PRICE_OUT) * factor
    print(
        f"  estimate: ~{in_tok / 1e6:.1f}M input + ~{out_tok / 1e6:.1f}M output tokens"
        f"  ~${cost:.2f} at Haiku 4.5 rates{' (batch, 50% off)' if batch_mode else ''}"
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Batch-API benchmark runner for Claude as an ICLR 2024 peer reviewer. "
            "Resumable via outputs/paper_status_<model>.csv. NOTE: the run lock "
            "only guards this script — do not run peer_review_2.py against the "
            "same --model at the same time."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-papers", type=int, default=5, help="how many papers to review")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id")
    p.add_argument("--seed", type=int, default=42, help="sampling random_state")
    p.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="Review-5K split to sample papers from",
    )
    p.add_argument(
        "--mode",
        choices=("batch", "live", "fetch"),
        default="batch",
        help=(
            "batch = Messages Batches (50%% cheaper); live = per-paper calls; "
            "fetch = download papers to --cache-dir and stop"
        ),
    )
    p.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "review only papers already in --cache-dir; never contact OpenReview. "
            "Pair with a completed (or still-running) --mode fetch."
        ),
    )
    p.add_argument(
        "--only-unreviewed",
        action="store_true",
        help=(
            "fetch mode: download only papers that --model has not yet reviewed, "
            "per paper_status_<model>.csv in --out-dir"
        ),
    )
    p.add_argument(
        "--fetch-rate",
        type=float,
        default=25.0,
        help=(
            "fetch mode: OpenReview requests per hour. The observed account limit "
            "is ~26/hour; a 429 is still handled, this only avoids provoking one"
        ),
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="papers fetched and submitted per batch; bounds resident paper text",
    )
    p.add_argument(
        "--poll-interval", type=float, default=30.0, help="seconds between batch status polls"
    )
    p.add_argument(
        "--max-output-tokens", type=int, default=2048, help="max_tokens for each review"
    )
    p.add_argument(
        "--concurrency", type=int, default=4, help="live mode only: in-flight requests"
    )
    p.add_argument(
        "--retry-wait",
        type=float,
        default=10.0,
        help="base seconds to wait after a retryable error with no retry-after header",
    )
    p.add_argument(
        "--max-attempts", type=int, default=5, help="attempts per API call before giving up"
    )
    p.add_argument(
        "--no-trim",
        action="store_true",
        help="keep the bibliography and appendix (roughly doubles input tokens)",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="hard cap on paper characters, applied after trimming; 0 = no cap",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent / "outputs",
        help="directory for CSVs, reports, and the resume ledger",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).parent / ".paper_cache",
        help=(
            "where converted paper Markdown is kept across runs (~90 KB/paper, "
            "~240 MB for the full 2715). Pass an empty string to disable caching, "
            "though that makes --mode fetch and --cache-only pointless"
        ),
    )
    p.add_argument(
        "--score-only",
        action="store_true",
        help=(
            "skip the review phase and score the reviews already on disk; "
            "the report then covers only the papers reviewed so far"
        ),
    )
    args = p.parse_args(argv)
    if args.cache_dir is not None and str(args.cache_dir) in ("", "."):
        args.cache_dir = None
    if args.mode == "fetch" and args.cache_dir is None:
        p.error("--mode fetch needs a --cache-dir to write to")
    if args.cache_only and args.cache_dir is None:
        p.error("--cache-only needs a --cache-dir to read from")
    if args.fetch_rate <= 0:
        p.error("--fetch-rate must be positive")
    return args


def run_fetch_phase(args: argparse.Namespace) -> int:
    """`--mode fetch`: fill the cache, then stop.

    Locked on the cache directory rather than the model, because the download
    is model-independent — and because a `--cache-only` review run must be able
    to proceed against the same cache at the same time.
    """
    review_df = load_review_5k(args.split)
    paper_df = review_df.drop_duplicates("id").reset_index(drop=True)
    print(f"papers with exactly 4 human reviews: {len(paper_df)}")

    sample = paper_df.sample(min(args.n_papers, len(paper_df)), random_state=args.seed)
    paper_ids = list(sample["id"])
    if args.only_unreviewed:
        # Fill only what --model still has to review, e.g. on a machine that has
        # the run's outputs but not the cache: 215 papers is hours, 2715 is days.
        slug = args.model.replace("/", "_") + ("_test" if args.split == "test" else "")
        ledger_path = args.out_dir / f"paper_status_{slug}.csv"
        done: set[str] = set()
        if ledger_path.is_file():
            with ledger_path.open(encoding="utf-8") as fh:
                done = {r["id"] for r in csv.DictReader(fh) if r.get("reviewed_by_claude") == REVIEWED}
        paper_ids = [pid for pid in paper_ids if pid not in done]
        print(f"--only-unreviewed: {len(done)} already reviewed per {ledger_path}; "
              f"fetching for the other {len(paper_ids)}")

    fetch_ledger = StatusLedger(
        args.out_dir / "fetch_status.csv", status_column="fetched", ok_value=FETCHED
    )
    with RunLock(args.out_dir / ".lock_fetch"), fetch_ledger:
        fetcher = ReAuthPaperFetcher(
            cache_dir=args.cache_dir, limiter=RateLimiter(args.fetch_rate)
        )
        fetched, failed = run_fetch_mode(paper_ids, fetcher, fetch_ledger, args)
        print(f"\nDownloaded {fetched} new paper(s), {failed} failed")
    ledger_df = fetch_ledger.compact()

    print_ledger_summary(
        ledger_df, expected=len(paper_ids), column="fetched", ok_value=FETCHED
    )
    cached = len(list(args.cache_dir.glob("*.md")))
    size_mb = sum(f.stat().st_size for f in args.cache_dir.glob("*.md")) / 1e6
    print(f"\nCache: {cached} papers, {size_mb:.0f} MB in {args.cache_dir}")
    missing = sum(
        1 for pid in paper_ids
        if not (args.cache_dir / _cache_name(pid)).exists()
    )
    if missing:
        print(f"{missing} of {len(paper_ids)} sampled papers still missing; rerun to continue.")
    else:
        print("Every sampled paper is cached. Review with:")
        print(
            f"  python {Path(__file__).name} --n-papers {args.n_papers} "
            f"--seed {args.seed} --cache-only"
        )
    return 0


def _cache_name(paper_id: str) -> str:
    """Mirror of PaperFetcher._cache_path's naming, without needing an instance."""
    return f"{hashlib.sha1(paper_id.encode()).hexdigest()[:16]}.md"


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "_")
    if args.split == "test":
        slug += "_test"  # keep test reviews, ledger and lock apart from the train run

    if args.mode == "fetch":
        return run_fetch_phase(args)

    with RunLock(args.out_dir / f".lock_{slug}"):
        # ---- data --------------------------------------------------------- #
        review_df = load_review_5k(args.split)
        paper_df = review_df.drop_duplicates("id").reset_index(drop=True)
        print(f"papers with exactly 4 human reviews: {len(paper_df)}")

        sample = paper_df.sample(min(args.n_papers, len(paper_df)), random_state=args.seed)
        # Keyed over the whole dataset, not just the sample, so a batch resumed
        # under a different --n-papers still resolves its human labels.
        rows_by_id = {row["id"]: row for _, row in paper_df.iterrows()}

        reviews_path = args.out_dir / f"reviews_{slug}.jsonl"
        store = ReviewStore(reviews_path)
        batch_log = BatchLog(args.out_dir / f"batches_{slug}.jsonl")

        ledger = StatusLedger(args.out_dir / f"paper_status_{slug}.csv")
        with ledger:
            seeded = ledger.seed(store.completed_ids(), "seeded_from_jsonl")
            if seeded:
                print(f"Seeded {seeded} previously-reviewed paper(s) into the ledger")

            pending = [pid for pid in sample["id"] if not ledger.is_done(pid)]
            retrying = sum(
                1 for pid in pending if ledger.status.get(pid, ("", ""))[0] == FAILED
            )
            print(
                f"Sampled {len(sample)}; {len(sample) - len(pending)} already reviewed, "
                f"{len(pending)} pending ({retrying} retrying after an earlier failure)"
            )

            if args.cache_only:
                # Reviewing only what has landed is the point of --cache-only,
                # but silently reviewing 40 papers when 2715 were asked for
                # would quietly produce statistics for the wrong sample.
                have = [pid for pid in pending if (args.cache_dir / _cache_name(pid)).exists()]
                if len(have) < len(pending):
                    print(
                        f"  --cache-only: {len(have)} of {len(pending)} pending papers "
                        f"are cached; the other {len(pending) - len(have)} are skipped "
                        f"until --mode fetch downloads them"
                    )
                pending = have

            if args.score_only:
                # Report on what has landed so far. The sample is drawn in
                # random order and reviewed in order, so the reviewed prefix
                # is itself a random subsample — the statistics stay unbiased,
                # they are just computed at a smaller n.
                if pending or batch_log.uncollected():
                    print(
                        f"  --score-only: skipping {len(pending)} pending paper(s); "
                        "scoring the reviews already on disk"
                    )
                pending = []

            if pending:
                mean_chars = 40_000 if not args.no_trim else 80_000
                estimate_cost(len(pending), mean_chars, args.mode == "batch")

            # ---- review --------------------------------------------------- #
            written = 0
            if not args.score_only and (pending or batch_log.uncollected()):
                if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                    # Not fatal: the SDK also resolves an `ant auth login`
                    # profile. preflight.py checks credentials without spending.
                    print("  ANTHROPIC_API_KEY not set; using the SDK's default credentials")
                fetcher = ReAuthPaperFetcher(
                    cache_dir=args.cache_dir, cache_only=args.cache_only
                )
                with store:
                    if args.mode == "batch":
                        written = run_batch_mode(
                            pending, rows_by_id, fetcher, store, ledger,
                            batch_log, anthropic.Anthropic(), args,
                        )
                    else:
                        written = asyncio.run(
                            run_live_mode(pending, rows_by_id, fetcher, store, ledger, args)
                        )
                print(f"\nWrote {written} new reviews to {reviews_path}")

        # Compact only after the append handle is closed — rewriting the file
        # underneath an open handle corrupts it on Windows.
        ledger_df = ledger.compact()

    print_ledger_summary(ledger_df, expected=len(sample))

    # ---- score -------------------------------------------------------------- #
    res_df = store.to_frame()
    if not res_df.empty:
        res_df = res_df[res_df["id"].isin(set(sample["id"]))]
        # Guard against duplicates left by any earlier unlocked concurrent run.
        res_df = res_df.drop_duplicates("id", keep="last").reset_index(drop=True)
    if res_df.empty:
        print("No papers were reviewed successfully — nothing to score.")
        return 1

    res_df.to_csv(args.out_dir / f"claude_reviews_{slug}.csv", index=False)
    res_df.to_parquet(args.out_dir / f"claude_reviews_{slug}.parquet", index=False)
    print("n results:", len(res_df))

    res_df["human_mean_rate"] = res_df["human_rates"].apply(lambda r: sum(r) / len(r))
    res_df["ai_mean_rate"] = res_df["rates"].apply(lambda r: sum(r) / len(r))

    kappa = decision_kappa(res_df["human_decision"], res_df["decision"])
    agree = (res_df["human_decision"] == res_df["decision"]).mean()
    rho, p = safe_corr(spearmanr, res_df["acceptance_probability"], res_df["human_mean_rate"])
    rho_rate, p_s = safe_corr(spearmanr, res_df["ai_mean_rate"], res_df["human_mean_rate"])
    r_rate, p_p = safe_corr(pearsonr, res_df["ai_mean_rate"], res_df["human_mean_rate"])

    print(f"Decision agreement: {agree:.1%}")
    print(f"Cohen's kappa:      {kappa:.3f}")
    print(f"Spearman rho:       {rho:.3f} (p={p:.3g})")
    print(f"Spearman rho (AI rate vs human rate): {rho_rate:.3f} (p={p_s:.3g})")
    print(f"Pearson  r  (AI rate vs human rate):  {r_rate:.3f} (p={p_p:.3g})")

    if np.isnan([kappa, rho, rho_rate, r_rate]).any():
        print(
            f"\nNote: some statistics are undefined at n={len(res_df)} "
            "(single class, or no variance to correlate). Increase --n-papers."
        )

    h_kappa, unanimous, rates_mat = human_upper_bound(paper_df)
    print(f"Human Fleiss' kappa (4 reviewers): {h_kappa:.3f}")
    print(f"Unanimous papers:                  {unanimous.mean():.1%}")
    print(f"Mean std of reviewer scores:       {rates_mat.std(axis=1).mean():.2f}")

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
