# -*- coding: utf-8 -*-
"""Review the already-cached papers through OpenRouter instead of Anthropic.

This is the *review half* of `peer_review_batch.py` and nothing else. It never
contacts OpenReview, never downloads a PDF, and never writes to the cache: the
sample is simply "every paper already sitting in `--cache-dir`", which is what
`peer_review_batch.py --mode fetch` spent days producing. Fetching stays that
script's job; this one only spends inference tokens.

Everything else — the prompt, the `ReviewOutput` schema, the JSONL checkpoint,
the status ledger, the submitted-batch log, the run lock, the metrics and the
reports — is imported from `peer_review_2.py` and `peer_review_batch.py`, both
of which are left untouched. There is still exactly one prompt and one parser in
this repo.

Papers are sent whole
---------------------
Unlike `peer_review_batch.py`, which trims each paper at its bibliography to
halve input tokens, this script sends the full document — references, appendix
and all. Pass `--trim` to get the cheaper behaviour back. Nothing else shortens
a paper either: `--max-chars` defaults to 0 (no cap).

Durability, unchanged from `peer_review_batch.py`
-------------------------------------------------
* **Every review is fsynced the moment it lands** in `reviews_<slug>.jsonl`, so
  an interrupted run loses at most the requests still in flight.
* **A status ledger** (`paper_status_<slug>.csv`) records REVIEWED or FAILED
  with a reason for every paper, and a rerun skips whatever is REVIEWED.
  Failures are retried on the next run; nothing is dropped silently.
* **Submitted batches are logged before polling starts**, so a crash between
  submission and collection re-collects the batch instead of paying for it
  twice — which matters more here than upstream, because OpenRouter's window is
  24 hours and results are only readable once the whole batch completes.
* **A run lock** stops two shells from appending to the same JSONL.

OpenRouter specifics
--------------------
* **Batch API** (beta): `POST /api/beta/batches` with an inline `requests`
  array — no file upload — billed at ~50% of the model's sync price, with a 24h
  completion window. Results come back *inline* on the polling response once the
  batch reaches `completed`; there is no separate download endpoint and no
  partial read, so a batch is all-or-nothing and `--batch-size` bounds both the
  POST body and how much work a single failure puts back in the queue.
* **Structured outputs** are requested with `response_format: json_schema`
  (`strict: true`) plus `provider.require_parameters`, which keeps the request
  away from provider endpoints that would ignore the schema. The response is
  still validated back through `ReviewOutput`, and the parser tolerates a code
  fence or surrounding prose for models where the schema is only advisory.

Usage
-----
    # what would run, and what it would cost — no requests sent
    python openrouter_review.py --dry-run

    # submit and wait (default): 50% cheaper, up to 24h per batch
    python openrouter_review.py --model openai/gpt-4.1-mini

    # submit everything and walk away; collect later (or after a crash)
    python openrouter_review.py --no-wait
    python openrouter_review.py --mode collect

    # per-paper calls — for a quick pilot where waiting on a batch is silly
    python openrouter_review.py --mode live --limit 5

    # a model without json_schema support needs --no-structured, or provider
    # routing finds no endpoint and answers 404
    python openrouter_review.py --mode live --limit 5 --no-structured

Credentials: `OPENROUTER_API_KEY` for the reviews, `HF_TOKEN` for the dataset
(needed for the human labels and to map cache files back to paper ids). Both are
read from the `.env` next to this script, exactly as in `peer_review_2.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd
from pydantic import ValidationError
from scipy.stats import pearsonr, spearmanr

from peer_review_2 import (
    ICLR_SYSTEM_PROMPT,
    ReviewOutput,
    ReviewStore,
    decision_kappa,
    difficulty_tier,
    human_upper_bound,
    load_review_5k,
    print_qualitative,
    require_env,
    safe_corr,
    write_reports,
)
from peer_review_batch import (
    FAILED,
    REVIEW_SCHEMA,
    BatchLog,
    RunLock,
    StatusLedger,
    _cache_name,
    chunked,
    humanize,
    print_ledger_summary,
    record_review,
    trim_paper,
)

# --------------------------------------------------------------------------- #
# OpenRouter
# --------------------------------------------------------------------------- #
import os as _os
API_ROOT = _os.environ.get("REVIEW_API_ROOT", "https://openrouter.ai/api").rstrip("/")
CHAT_URL = _os.environ.get(
    "REVIEW_CHAT_URL", f"{API_ROOT}/v1/chat/completions"
)
BATCH_URL = f"{API_ROOT}/beta/batches"
MODELS_URL = f"{API_ROOT}/v1/models"
CHAT_ENDPOINT = "/v1/chat/completions"  # the batch API's `endpoint` discriminator

# Any OpenRouter slug works. Note that this one is a *reasoning* model with no
# json_schema support, so it needs `--no-structured` (otherwise provider routing
# 404s) and a generous `--max-output-tokens` (reasoning tokens are drawn from the
# same budget as the answer). `--list-models` prints the slugs that do support
# structured outputs, with prices.
DEFAULT_MODEL = "stealth/ox-alpha"

# OpenRouter surfaces upstream rate limits and outages with the usual codes.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 524, 529}
MAX_BACKOFF_SECONDS = 300.0

# A batch's terminal states. `results` is only ever populated on `completed`.
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}

# Give up on a batch that outlives its own completion window by a wide margin,
# rather than polling forever against a stuck job.
MAX_BATCH_WAIT_SECONDS = 26 * 3600.0

# Big bodies (a 200-paper batch is ~8 MB of JSON) and slow single completions
# both need a read timeout far above httpx's 5s default.
TIMEOUT = httpx.Timeout(connect=30.0, read=900.0, write=900.0, pool=30.0)


def auth_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {require_env('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json",
        "X-Title": "peer-review-agent",
    }


# --------------------------------------------------------------------------- #
# Request construction
# --------------------------------------------------------------------------- #
def build_body(
    paper_text: str,
    *,
    model: Optional[str],
    max_output_tokens: int,
    structured: bool,
    require_parameters: bool,
    include_usage: bool,
) -> dict:
    """One chat-completions body, shared by batch and live mode.

    `model` is None inside a batch: the batch carries a top-level model that
    every request inherits, and a body that repeats it must match exactly or the
    whole submission is rejected — so it is simply omitted there.
    """
    body: dict[str, Any] = {}
    if model is not None:
        body["model"] = model
    body["max_tokens"] = max_output_tokens
    body["messages"] = [
        {"role": "system", "content": ICLR_SYSTEM_PROMPT},
        {"role": "user", "content": f"Full paper text:\n\n{paper_text}"},
    ]
    if structured:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "review_output",
                "strict": True,
                # REVIEW_SCHEMA is the pydantic schema with the keywords the
                # strict-mode validators reject already stripped out; the
                # constraints it drops are re-applied by ReviewOutput below.
                "schema": REVIEW_SCHEMA,
            },
        }
        if require_parameters:
            # Route only to provider endpoints that actually honour
            # response_format, instead of silently landing on one that treats
            # the schema as a suggestion.
            body["provider"] = {"require_parameters": True}
    if include_usage:
        body["usage"] = {"include": True}
    return body


def build_batch_payload(model: str, requests: list[dict]) -> str:
    """Serialise a batch submission with `endpoint` and `model` before `requests`.

    Not cosmetic: the API stream-parses the body so it can accept a very large
    `requests` array without buffering it, and returns 400 if `requests` arrives
    first. Python dicts preserve insertion order and `json.dumps` respects it, so
    building the dict in this order is the whole fix — but never add
    `sort_keys=True` here.
    """
    return json.dumps(
        {"endpoint": CHAT_ENDPOINT, "model": model, "requests": requests},
        ensure_ascii=False,
    )


# --------------------------------------------------------------------------- #
# Response parsing
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class ReviewParseError(ValueError):
    """A response that cannot become a ReviewOutput, with a ledger reason."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason


def parse_review_text(text: str) -> ReviewOutput:
    """Validate model text into a ReviewOutput, tolerating a wrapper.

    With `strict: true` the text is already exactly the schema. Without it — a
    provider that ignores `response_format`, or `--no-structured` — models
    routinely wrap the object in a ```json fence or a sentence of preamble, and
    throwing that away is cheaper than re-sending a 10k-token paper.
    """
    text = (text or "").strip()
    if not text:
        raise ReviewParseError("empty_content", "model returned no text")

    candidates = [text]
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    last: Optional[Exception] = None
    for candidate in candidates:
        try:
            return ReviewOutput.model_validate_json(candidate)
        except ValidationError as e:
            last = e
    raise ReviewParseError("schema_violation", str(last)[:300])


def review_from_completion(body: dict) -> ReviewOutput:
    """Pull the review out of a chat-completions body, or say why we can't."""
    if isinstance(body.get("error"), dict):
        # OpenRouter can report an upstream failure inside a 200 response.
        err = body["error"]
        raise ReviewParseError(
            f"api_error:{err.get('code', 'unknown')}", str(err.get("message", ""))[:300]
        )

    choices = body.get("choices") or []
    if not choices:
        raise ReviewParseError("no_choices", "response carried no choices")
    choice = choices[0]
    message = choice.get("message") or {}

    if message.get("refusal"):
        raise ReviewParseError("refusal", str(message["refusal"])[:300])

    content = message.get("content")
    if isinstance(content, list):
        # Some providers return the OpenAI "content parts" array.
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    if not (content or "").strip():
        if choice.get("finish_reason") == "length":
            # Distinguished from a plain empty answer because the fix is
            # different: raise --max-output-tokens.
            raise ReviewParseError("truncated", "hit max_tokens before any content")
        raise ReviewParseError("empty_content", "model returned no text")

    try:
        return parse_review_text(content)
    except ReviewParseError:
        if choice.get("finish_reason") == "length":
            raise ReviewParseError("truncated", "output cut off at max_tokens")
        raise


# --------------------------------------------------------------------------- #
# HTTP with retries
# --------------------------------------------------------------------------- #
def retry_after_seconds(headers: Any) -> Optional[float]:
    """Honour the server's requested delay, preferring the millisecond header."""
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


def error_text(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        return str(payload["error"].get("message", payload["error"]))[:300]
    return json.dumps(payload)[:300]


def backoff_delay(attempt: int, base_wait: float, requested: Optional[float]) -> float:
    wait = requested if requested is not None else min(base_wait * (2**attempt), MAX_BACKOFF_SECONDS)
    return wait + random.uniform(0, 1)  # jitter so parallel workers desynchronise


class HttpError(RuntimeError):
    """A request that failed every attempt, carrying a ledger reason."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def routing_hint(detail: str) -> Optional[str]:
    """Translate OpenRouter's routing 404 into the flag that fixes it.

    `provider.require_parameters` filters out every endpoint that does not
    support each parameter in the request, and `response_format: json_schema`
    needs the `structured_outputs` capability specifically — a model listing only
    `response_format` supports `json_object` and nothing more. When no endpoint
    survives the filter the API answers 404 "No endpoints found", which reads
    like a bad model slug but almost never is.
    """
    lowered = detail.lower()
    if "no endpoints found" not in lowered and "no allowed providers" not in lowered:
        return None
    return (
        "  hint: no provider endpoint for this model accepts these parameters.\n"
        "        Most often the model has no structured-output support: rerun with\n"
        "        --no-structured (the prompt already demands strict JSON, and the\n"
        "        parser tolerates a code fence), or pick a model from --list-models."
    )


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_attempts: int,
    base_wait: float,
    label: str,
    **kwargs,
) -> httpx.Response:
    """Sync request that retries rate limits, 5xx, and dropped connections."""
    for attempt in range(max_attempts):
        try:
            response = client.request(method, url, **kwargs)
            if response.status_code < 400:
                return response
            if response.status_code not in RETRYABLE_STATUS:
                raise HttpError(
                    f"http_{response.status_code}",
                    f"{response.status_code}: {error_text(response)}",
                )
            reason = f"http_{response.status_code}"
            detail = f"{response.status_code}: {error_text(response)}"
            wait = retry_after_seconds(response.headers)
        except httpx.HTTPError as e:
            reason, detail, wait = f"connection_error:{type(e).__name__}", str(e)[:300], None

        if attempt == max_attempts - 1:
            raise HttpError(reason, detail)
        delay = backoff_delay(attempt, base_wait, wait)
        print(f"  {label}: {detail[:160]} - retrying in {delay:.1f}s")
        time.sleep(delay)
    raise AssertionError("unreachable")


async def arequest_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_attempts: int,
    base_wait: float,
    label: str,
    **kwargs,
) -> httpx.Response:
    """Async twin of `request_with_retry`, used by live mode."""
    for attempt in range(max_attempts):
        try:
            response = await client.request(method, url, **kwargs)
            if response.status_code < 400:
                return response
            if response.status_code not in RETRYABLE_STATUS:
                raise HttpError(
                    f"http_{response.status_code}",
                    f"{response.status_code}: {error_text(response)}",
                )
            reason = f"http_{response.status_code}"
            detail = f"{response.status_code}: {error_text(response)}"
            wait = retry_after_seconds(response.headers)
        except httpx.HTTPError as e:
            reason, detail, wait = f"connection_error:{type(e).__name__}", str(e)[:300], None

        if attempt == max_attempts - 1:
            raise HttpError(reason, detail)
        delay = backoff_delay(attempt, base_wait, wait)
        print(f"  {label}: {detail[:160]} - retrying in {delay:.1f}s")
        await asyncio.sleep(delay)
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- #
# The cached sample
# --------------------------------------------------------------------------- #
def cached_paper_ids(cache_dir: Path, paper_df: pd.DataFrame) -> tuple[list[str], int, int]:
    """Every dataset paper whose converted Markdown is already on disk.

    The cache is keyed by `sha1(paper_id)[:16]`, which is one-way, so the ids are
    recovered by hashing the dataset instead of the filenames. Returns the ids in
    a stable order plus counts of cache files that belong to no current dataset
    row and of files that are empty (a truncated write from an old run — those
    are excluded so a rerun of the fetch phase can replace them).
    """
    by_name = {_cache_name(pid): pid for pid in paper_df["id"]}
    found: list[str] = []
    unknown = empty = 0
    for path in cache_dir.glob("*.md"):
        paper_id = by_name.get(path.name)
        if paper_id is None:
            unknown += 1
            continue
        if path.stat().st_size == 0:
            empty += 1
            continue
        found.append(paper_id)
    found.sort()  # deterministic: --limit always takes the same papers
    return found, unknown, empty


def read_paper(cache_dir: Path, paper_id: str, *, trim: bool, max_chars: int) -> Optional[str]:
    path = cache_dir / _cache_name(paper_id)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    text = trim_paper(text, enabled=trim, max_chars=max_chars)
    return text or None


def load_texts(
    cache_dir: Path,
    paper_ids: list[str],
    ledger: StatusLedger,
    *,
    trim: bool,
    max_chars: int,
) -> dict[str, str]:
    """Read one chunk of papers off disk, failing the unreadable ones."""
    texts: dict[str, str] = {}
    for paper_id in paper_ids:
        text = read_paper(cache_dir, paper_id, trim=trim, max_chars=max_chars)
        if text is None:
            ledger.mark(paper_id, FAILED, "cache_unreadable")
            continue
        texts[paper_id] = text
    return texts


# --------------------------------------------------------------------------- #
# Cost estimate
# --------------------------------------------------------------------------- #
def model_pricing(model: str) -> Optional[tuple[float, float]]:
    """(prompt, completion) USD per token, straight from OpenRouter's catalogue."""
    try:
        with httpx.Client(timeout=30.0) as client:
            data = client.get(MODELS_URL).json()["data"]
    except Exception:
        return None  # an estimate is a nicety; never fail the run over it
    for entry in data:
        if entry.get("id") == model:
            pricing = entry.get("pricing") or {}
            try:
                return float(pricing["prompt"]), float(pricing["completion"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def estimate_cost(model: str, total_chars: int, n_papers: int, batch: bool) -> None:
    in_tok = total_chars / 4  # ~4 chars/token on English prose
    out_tok = n_papers * 600  # measured mean for this schema
    print(f"  ~{in_tok / 1e6:.1f}M input + ~{out_tok / 1e6:.2f}M output tokens")
    prices = model_pricing(model)
    if prices is None:
        print(f"  (no published price for {model}; skipping the cost estimate)")
        return
    price_in, price_out = prices
    cost = (in_tok * price_in + out_tok * price_out) * (0.5 if batch else 1.0)
    print(
        f"  estimate: ~${cost:.2f} at {model} rates"
        f"{' (batch, ~50% off)' if batch else ''}"
    )


def list_models() -> int:
    """Print the models that advertise structured-output support, with prices."""
    with httpx.Client(timeout=60.0) as client:
        response = client.get(MODELS_URL, params={"supported_parameters": "structured_outputs"})
        response.raise_for_status()
        data = response.json()["data"]
    rows = []
    for entry in data:
        pricing = entry.get("pricing") or {}
        try:
            price_in = float(pricing["prompt"]) * 1e6
            price_out = float(pricing["completion"]) * 1e6
        except (KeyError, TypeError, ValueError):
            continue
        rows.append((price_in + price_out, entry["id"], price_in, price_out,
                     entry.get("context_length") or 0))
    rows.sort()
    print(f"{len(rows)} models support structured outputs, cheapest first")
    print(f"{'model':<52}{'$/Mtok in':>11}{'$/Mtok out':>12}{'context':>10}")
    for _, model, price_in, price_out, context in rows:
        print(f"{model:<52}{price_in:>11.3f}{price_out:>12.3f}{context:>10,}")
    return 0


# --------------------------------------------------------------------------- #
# Batch mode
# --------------------------------------------------------------------------- #
def submit_batch(
    client: httpx.Client, model: str, requests: list[dict], args: argparse.Namespace
) -> str:
    payload = build_batch_payload(model, requests)
    response = request_with_retry(
        client,
        "POST",
        BATCH_URL,
        content=payload.encode("utf-8"),
        max_attempts=args.max_attempts,
        base_wait=args.retry_wait,
        label="batch submit",
    )
    batch = response.json()
    batch_id = batch.get("id")
    if not batch_id:
        raise HttpError("bad_submit_response", json.dumps(batch)[:300])
    return batch_id


def poll_batch(
    client: httpx.Client, batch_id: str, args: argparse.Namespace
) -> Optional[dict]:
    """Block until the batch is terminal. None means it vanished (30-day GC)."""
    url = f"{BATCH_URL}/{batch_id}"
    started = time.monotonic()
    while True:
        try:
            response = request_with_retry(
                client, "GET", url,
                max_attempts=args.max_attempts,
                base_wait=args.retry_wait,
                label=f"batch {batch_id}",
            )
        except HttpError as e:
            if e.reason == "http_404":
                return None
            raise

        batch = response.json()
        status = batch.get("status", "unknown")
        if status in TERMINAL_STATUSES:
            return batch

        counts = batch.get("request_counts") or {}
        elapsed = time.monotonic() - started
        print(
            f"  batch {batch_id}: {status} "
            f"({counts.get('completed', 0)}/{counts.get('total', 0)} done, "
            f"{counts.get('failed', 0)} failed) - {humanize(elapsed)} elapsed"
        )
        if elapsed > MAX_BATCH_WAIT_SECONDS:
            print(
                f"  batch {batch_id} is still {status} after {humanize(elapsed)}; "
                f"leaving it uncollected - rerun with --mode collect later"
            )
            return None
        time.sleep(args.poll_interval)


def result_reason(result: dict) -> str:
    """Turn a failed batch result item into a short ledger reason."""
    error = result.get("error")
    if isinstance(error, dict):
        code = error.get("code") or error.get("type") or "unknown"
        return f"api_error:{code}"
    response = result.get("response") or {}
    status = response.get("status_code")
    return f"http_{status}" if status else "api_error:unknown"


def collect_batch(
    client: httpx.Client,
    record: dict,
    store: ReviewStore,
    ledger: StatusLedger,
    batch_log: BatchLog,
    rows_by_id: dict,
    args: argparse.Namespace,
) -> tuple[int, int]:
    """Drain one batch into the review store and the ledger.

    A batch that is gone, still running, or terminal-but-resultless is left
    *uncollected* rather than written off: the next `--mode collect` retries it,
    and only an explicit terminal failure burns the papers it carried.
    """
    batch_id = record["batch_id"]
    submitted = list(record.get("paper_ids", []))
    batch = poll_batch(client, batch_id, args)

    if batch is None:
        print(f"  batch {batch_id}: not retrievable right now; still uncollected")
        return 0, 0

    status = batch.get("status")
    results = batch.get("results")
    if status != "completed" or results is None:
        if status == "completed":
            # Terminal but empty: a transient server-side state, not a verdict.
            print(f"  batch {batch_id}: completed with no results payload; leaving uncollected")
            return 0, 0
        for paper_id in submitted:
            # Never demote a paper another batch already reviewed.
            if not ledger.is_done(paper_id):
                ledger.mark(paper_id, FAILED, f"batch_{status}")
        batch_log.mark_collected(batch_id)
        detail = json.dumps(batch.get("error"))[:200] if batch.get("error") else ""
        print(f"  batch {batch_id}: {status}; {len(submitted)} papers failed {detail}")
        return 0, len(submitted)

    written = failed = 0
    seen: set[str] = set()
    for result in results:
        paper_id = result.get("custom_id")
        if paper_id is None:
            continue
        seen.add(paper_id)
        if ledger.is_done(paper_id):
            continue  # already recorded, e.g. by an overlapping earlier batch

        response = result.get("response") or {}
        if result.get("error") or response.get("status_code", 200) >= 400:
            ledger.mark(paper_id, FAILED, result_reason(result))
            failed += 1
            continue

        try:
            review = review_from_completion(response.get("body") or {})
        except ReviewParseError as e:
            ledger.mark(paper_id, FAILED, e.reason)
            print(f"  {paper_id}: {e.reason}: {e}")
            failed += 1
            continue

        row = rows_by_id.get(paper_id)
        if row is None:
            # Only reachable if the dataset filter changed between runs.
            ledger.mark(paper_id, FAILED, "not_in_dataset")
            failed += 1
            continue

        record_review(store, ledger, paper_id, review, row, args.model_label)
        written += 1

    # A submitted request that produced no result at all still needs a row,
    # otherwise it would look untouched rather than failed.
    for paper_id in submitted:
        if paper_id not in seen and not ledger.is_done(paper_id):
            ledger.mark(paper_id, FAILED, "no_result")
            failed += 1

    batch_log.mark_collected(batch_id)
    usage = batch.get("usage") or {}
    cost = f", ${usage['cost']:.2f}" if isinstance(usage.get("cost"), (int, float)) else ""
    print(f"  batch {batch_id}: {written} reviewed, {failed} failed{cost}")
    return written, failed


def collect_pending(
    client: httpx.Client,
    store: ReviewStore,
    ledger: StatusLedger,
    batch_log: BatchLog,
    rows_by_id: dict,
    args: argparse.Namespace,
) -> int:
    """Collect every batch a previous run submitted but never drained."""
    leftovers = batch_log.uncollected()
    if not leftovers:
        return 0
    print(f"\nCollecting {len(leftovers)} uncollected batch(es)")
    written = 0
    for record in leftovers:
        got, _ = collect_batch(client, record, store, ledger, batch_log, rows_by_id, args)
        written += got
    return written


def run_batch_mode(
    pending: list[str],
    rows_by_id: dict,
    store: ReviewStore,
    ledger: StatusLedger,
    batch_log: BatchLog,
    args: argparse.Namespace,
) -> int:
    written = 0
    with httpx.Client(timeout=TIMEOUT, headers=auth_headers()) as client:
        # Drain first: spending money on new work while paid-for results sit
        # uncollected is the one mistake this whole log exists to prevent.
        written += collect_pending(client, store, ledger, batch_log, rows_by_id, args)

        remaining = [pid for pid in pending if not ledger.is_done(pid)]
        chunks = list(chunked(remaining, args.batch_size))
        for chunk_no, chunk in enumerate(chunks, 1):
            print(f"\n-- chunk {chunk_no}/{len(chunks)}: {len(chunk)} papers")
            texts = load_texts(
                args.cache_dir, chunk, ledger, trim=args.trim, max_chars=args.max_chars
            )
            if not texts:
                print("  nothing readable in this chunk; skipping")
                continue

            requests = [
                {
                    "custom_id": paper_id,
                    "body": build_body(
                        text,
                        model=None,  # inherited from the batch-level model
                        max_output_tokens=args.max_output_tokens,
                        structured=not args.no_structured,
                        require_parameters=not args.no_require_parameters,
                        include_usage=False,  # batches report usage in aggregate
                    ),
                }
                for paper_id, text in texts.items()
            ]
            submitted_ids = [r["custom_id"] for r in requests]
            chars = sum(len(t) for t in texts.values())
            # Drop the second reference to the text; `requests` now holds the
            # only copy, and it is released the moment the POST returns.
            texts.clear()

            print(f"  submitting {len(requests)} requests (~{chars // 4000}k input tokens)")
            try:
                batch_id = submit_batch(client, args.model, requests, args)
            except HttpError as e:
                # One rejected chunk must not kill a run that still has work it
                # can do; the papers stay FAILED and are retried next time.
                for paper_id in submitted_ids:
                    ledger.mark(paper_id, FAILED, f"submit_{e.reason}")
                print(f"  submit failed: {e}")
                hint = routing_hint(str(e))
                if hint:
                    print(hint)
                elif e.reason == "http_400":
                    print("  (if the schema or provider field was rejected, retry with "
                          "--no-require-parameters or --no-structured)")
                continue
            finally:
                requests.clear()

            # Recorded before any polling: a crash between submit and collect
            # must re-collect, never resubmit.
            batch_log.record(batch_id, submitted_ids)
            print(f"  submitted batch {batch_id}")

            if args.no_wait:
                continue

            got, _ = collect_batch(
                client,
                {"batch_id": batch_id, "paper_ids": submitted_ids},
                store, ledger, batch_log, rows_by_id, args,
            )
            written += got

        if args.no_wait and chunks:
            print(
                f"\nSubmitted {len(chunks)} batch(es) without waiting. "
                f"Collect them with:\n  python {Path(__file__).name} "
                f"--model {args.model} --mode collect"
            )
    return written


# --------------------------------------------------------------------------- #
# Live mode
# --------------------------------------------------------------------------- #
async def run_live_mode(
    pending: list[str],
    rows_by_id: dict,
    store: ReviewStore,
    ledger: StatusLedger,
    args: argparse.Namespace,
) -> int:
    """Per-paper calls, checkpointed one at a time — for pilots and small runs."""
    sem = asyncio.Semaphore(args.concurrency)
    total = len(pending)
    written = 0
    finished = 0
    cost = 0.0
    hinted = False

    async def review_one(client: httpx.AsyncClient, paper_id: str, text: str) -> None:
        nonlocal written, finished, cost
        async with sem:
            body = build_body(
                text,
                model=args.model,
                max_output_tokens=args.max_output_tokens,
                structured=not args.no_structured,
                require_parameters=not args.no_require_parameters,
                include_usage=True,
            )
            try:
                response = await arequest_with_retry(
                    client, "POST", CHAT_URL,
                    content=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                    max_attempts=args.max_attempts,
                    base_wait=args.retry_wait,
                    label=paper_id,
                )
                payload = response.json()
            except HttpError as e:
                ledger.mark(paper_id, FAILED, e.reason)
                finished += 1
                print(f"[{finished}/{total}] {paper_id} FAILED: {e}")
                nonlocal hinted
                hint = routing_hint(str(e))
                if hint and not hinted:
                    hinted = True  # the same 404 hits every paper; say it once
                    print(hint)
                return
            except ValueError as e:
                ledger.mark(paper_id, FAILED, "bad_json_response")
                finished += 1
                print(f"[{finished}/{total}] {paper_id} FAILED: {e}")
                return

            try:
                review = review_from_completion(payload)
            except ReviewParseError as e:
                ledger.mark(paper_id, FAILED, e.reason)
                finished += 1
                print(f"[{finished}/{total}] {paper_id} {e.reason}: {e}")
                return
            spent = (payload.get("usage") or {}).get("cost")
            if isinstance(spent, (int, float)):
                cost += float(spent)

        # Outside the semaphore: the write is durable before the slot is reused.
        record_review(store, ledger, paper_id, review, rows_by_id[paper_id], args.model_label)
        written += 1
        finished += 1
        print(f"[{finished}/{total}] saved {paper_id}")

    async with httpx.AsyncClient(timeout=TIMEOUT, headers=auth_headers()) as client:
        for chunk in chunked(pending, args.batch_size):
            texts = load_texts(
                args.cache_dir, chunk, ledger, trim=args.trim, max_chars=args.max_chars
            )
            await asyncio.gather(
                *[review_one(client, pid, text) for pid, text in texts.items()]
            )
            texts.clear()

    if cost:
        print(f"\nReported spend: ${cost:.2f}")
    return written


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_and_report(
    store: ReviewStore,
    paper_df: pd.DataFrame,
    review_df: pd.DataFrame,
    sample_ids: set[str],
    args: argparse.Namespace,
) -> int:
    """Same metrics and reports as the Anthropic runner, over this model's log."""
    res_df = store.to_frame()
    if not res_df.empty:
        res_df = res_df[res_df["id"].isin(sample_ids)]
        res_df = res_df.drop_duplicates("id", keep="last").reset_index(drop=True)
    if res_df.empty:
        print("No papers were reviewed successfully - nothing to score.")
        return 1

    slug = args.slug
    res_df.to_csv(args.out_dir / f"reviews_{slug}.csv", index=False)
    res_df.to_parquet(args.out_dir / f"reviews_{slug}.parquet", index=False)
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
            "(single class, or no variance to correlate)."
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
        model=args.model_label,
        agree=float(agree),
        kappa=float(kappa),
        human_kappa=float(h_kappa),
        unanimous=unanimous,
        rates_mat=rates_mat,
        out_dir=args.out_dir,
    )
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Review every already-cached paper through OpenRouter. Reuses the "
            "prompt, schema, checkpoint and metrics of peer_review_batch.py; "
            "never touches OpenReview. Resumable via "
            "outputs/paper_status_<slug>.csv."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model slug")
    p.add_argument(
        "--mode",
        choices=("batch", "live", "collect"),
        default="batch",
        help=(
            "batch = OpenRouter Batch API (~50%% cheaper, up to 24h); "
            "live = per-paper calls; "
            "collect = only drain batches an earlier run submitted"
        ),
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="batch mode: submit every chunk and exit without polling; collect later",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="review at most this many cached papers (lowest ids first); 0 = all",
    )
    p.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="Review-5K split to review; test outputs get a _test slug suffix",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help=(
            "papers per batch submission (and per live-mode chunk). Bounds the "
            "POST body — results come back inline, all-or-nothing, so a smaller "
            "batch also means a failure re-queues less work"
        ),
    )
    p.add_argument(
        "--poll-interval", type=float, default=60.0, help="seconds between batch status polls"
    )
    p.add_argument(
        "--max-output-tokens",
        type=int,
        default=16384,
        help=(
            "max_tokens for each review. Headroom is free — you are billed for "
            "tokens generated, not reserved — and reasoning models spend this "
            "same budget thinking before they emit any JSON, so a tight value "
            "shows up as `truncated` in the ledger"
        ),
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
        "--max-attempts", type=int, default=5, help="attempts per HTTP call before giving up"
    )
    p.add_argument(
        "--no-structured",
        action="store_true",
        help=(
            "drop response_format and rely on the prompt alone for JSON; needed "
            "for models without structured-output support"
        ),
    )
    p.add_argument(
        "--no-require-parameters",
        action="store_true",
        help=(
            "allow routing to providers that ignore response_format (widens "
            "availability, weakens the schema guarantee)"
        ),
    )
    p.add_argument(
        "--trim",
        action="store_true",
        help=(
            "cut each paper at its bibliography, dropping the references and the "
            "appendix (roughly halves input tokens). Off by default: the model "
            "sees the whole document"
        ),
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="hard cap on paper characters, applied after any --trim; 0 = no cap",
    )
    p.add_argument(
        "--ignore-skips",
        action="store_true",
        help=(
            "bypass the permanent-skip file entirely (neither read nor write): "
            "force-retry papers an earlier run gave up on, e.g. with --trim"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="report the sample and the cost estimate, then stop without spending",
    )
    p.add_argument(
        "--list-models",
        action="store_true",
        help="print OpenRouter models with structured-output support, then exit",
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
        help="the cache filled by `peer_review_batch.py --mode fetch`; read-only here",
    )
    args = p.parse_args(argv)
    if args.batch_size < 1:
        p.error("--batch-size must be at least 1")
    if args.concurrency < 1:
        p.error("--concurrency must be at least 1")
    # `model` is the wire slug; `model_label` is what gets recorded and reported,
    # so an OpenRouter run of a model is never confused with a direct-API run of
    # the same model in benchmark_metrics.csv.
    args.model_label = f"openrouter/{args.model}"
    args.slug = args.model_label.replace("/", "_")
    if args.split == "test":
        args.slug += "_test"  # keep test outputs apart from train ones
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_models:
        return list_models()

    # ---- free-models-only guard -------------------------------------- #
    # This account holds real credit, and an OpenRouter model id WITHOUT the
    # `:free` suffix is billed while the identical id with `:free` is not. So
    # refuse before any request is built. Keyed off the endpoint the request
    # would actually reach -- CHAT_URL (live) or BATCH_URL (batch) -- never
    # API_ROOT, which stays at the OpenRouter default even when REVIEW_CHAT_URL
    # redirects the run to another provider (run_zai.py, bigmodel.cn).
    _dest = BATCH_URL if args.mode == "batch" else CHAT_URL
    if "openrouter.ai" in _dest and not args.model.endswith(":free"):
        sys.exit(
            f"refusing to run billed model {args.model!r} against OpenRouter: only "
            f"`:free` model ids are permitted, because this benchmark must not spend "
            f"credit. Use {args.model}:free (and expect free-tier rate limits)."
        )

    if not args.cache_dir.is_dir():
        sys.exit(
            f"No paper cache at {args.cache_dir}.\n"
            f"Fill it first: python peer_review_batch.py --n-papers 2715 --mode fetch"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with RunLock(args.out_dir / f".lock_{args.slug}"):
        # ---- data --------------------------------------------------------- #
        review_df = load_review_5k(args.split)
        paper_df = review_df.drop_duplicates("id").reset_index(drop=True)
        print(f"papers with exactly 4 human reviews: {len(paper_df)}")

        cached, unknown, empty = cached_paper_ids(args.cache_dir, paper_df)
        print(f"cached papers matching the dataset: {len(cached)}")
        if unknown:
            print(f"  ({unknown} cache file(s) match no current dataset row - ignored)")
        if empty:
            print(f"  ({empty} empty cache file(s) - refetch them to include them)")
        if not cached:
            sys.exit("Nothing to review: the cache holds no dataset papers.")

        sample_ids = cached[: args.limit] if args.limit > 0 else cached
        # Keyed over the whole dataset, not just the sample, so a batch resumed
        # under a different --limit still resolves its human labels.
        rows_by_id = {row["id"]: row for _, row in paper_df.iterrows()}

        reviews_path = args.out_dir / f"reviews_{args.slug}.jsonl"
        store = ReviewStore(reviews_path)
        batch_log = BatchLog(args.out_dir / f"batches_{args.slug}.jsonl")
        ledger = StatusLedger(args.out_dir / f"paper_status_{args.slug}.csv")

        with ledger:
            seeded = ledger.seed(store.completed_ids(), "seeded_from_jsonl")
            if seeded:
                print(f"Seeded {seeded} previously-reviewed paper(s) into the ledger")

            pending = [pid for pid in sample_ids if not ledger.is_done(pid)]
            retrying = sum(
                1 for pid in pending if ledger.status.get(pid, ("", ""))[0] == FAILED
            )
            print(
                f"Sample {len(sample_ids)}; {len(sample_ids) - len(pending)} already "
                f"reviewed, {len(pending)} pending ({retrying} retrying after an "
                f"earlier failure)"
            )

            # Permanently skip papers the provider deterministically rejects.
            # A paper is skipped only with BOTH signals: repeated client-error
            # rejections (http_400/404/422 = the request itself is invalid for
            # this model, e.g. oversized paper overflows a small model's
            # context) AND an oversized paper cache (>140K chars). Either
            # signal alone is not enough: small papers hit transient 400s that
            # later succeed, and huge papers sometimes succeed. schema_violation
            # /bad_json (model-side output errors) skip on strikes alone.
            # Skips are recorded for the final report; prompt/schema/metrics
            # untouched. --ignore-skips bypasses this whole block to force-retry
            # given-up papers (e.g. with --trim).
            _SKIP_RULES = (("http_400", 3), ("http_404", 3), ("http_422", 3),
                           ("schema_violation", 5), ("bad_json_response", 5))
            _OUTPUT_SIDE = {"schema_violation", "bad_json_response"}
            _SIZE_GATE_CHARS = 140000
            skipped_path = args.out_dir / f"skipped_{args.slug}.txt"
            if args.ignore_skips:
                print("(--ignore-skips: bypassing permanent-skip rules)")
                newly_skipped = []
                already_skipped = set()
            else:
                already_skipped = (
                    {ln.split()[0] for ln in skipped_path.read_text().splitlines() if ln.split()}
                    if skipped_path.exists() else set()
                )
            try:
                _hist = pd.read_csv(ledger.path, dtype=str).fillna("")
                _fail = _hist[_hist[ledger.status_column] == FAILED]
                _counts = _fail.groupby(["id", "reason"]).size().to_dict()
            except Exception:  # noqa: BLE001 - empty/missing ledger
                _counts = {}
            newly_skipped = []
            if not args.ignore_skips:
                for _reason, _strikes in _SKIP_RULES:
                    for _pid in pending:
                        if _pid in already_skipped:
                            continue
                        if int(_counts.get((_pid, _reason), 0)) < _strikes:
                            continue
                        if _reason not in _OUTPUT_SIDE:
                            try:
                                _sz = _os.path.getsize(
                                    args.cache_dir / _cache_name(_pid))
                            except OSError:
                                _sz = 0
                            if _sz <= _SIZE_GATE_CHARS:
                                continue  # small paper: transient 400, keep retrying
                        already_skipped.add(_pid)
                        newly_skipped.append(
                            (_pid, _reason, _counts[(_pid, _reason)]))
            if newly_skipped:
                with skipped_path.open("a", encoding="utf-8") as _fh:
                    for _pid, _reason, _n in newly_skipped:
                        _fh.write(f"{_pid}\t{_reason}\t{_n}\n")
                print(
                    f"Permanently skipping {len(newly_skipped)} paper(s) "
                    f"(repeated deterministic failures): "
                    + ", ".join(f"{p} ({r}x{n})" for p, r, n in newly_skipped)
                )
            if already_skipped:
                _n_skip = len([p for p in sample_ids if p in already_skipped])
                pending = [p for p in pending if p not in already_skipped]
                print(f"Excluded {_n_skip} permanently-skipped paper(s) from pending")

            uncollected = batch_log.uncollected()
            if uncollected:
                print(f"{len(uncollected)} batch(es) from an earlier run await collection")

            if args.mode == "collect":
                pending = []
                if not uncollected:
                    print("Nothing to collect.")

            if pending:
                total_chars = sum(
                    len(read_paper(args.cache_dir, pid, trim=args.trim,
                                   max_chars=args.max_chars) or "")
                    for pid in pending
                )
                estimate_cost(args.model, total_chars, len(pending), args.mode == "batch")

            if args.dry_run:
                print("\n--dry-run: stopping before any request is sent.")
                return 0

            # ---- review --------------------------------------------------- #
            written = 0
            if pending or uncollected:
                require_env("OPENROUTER_API_KEY")
                with store:
                    if args.mode == "live":
                        written = asyncio.run(
                            run_live_mode(pending, rows_by_id, store, ledger, args)
                        )
                    elif args.mode == "collect":
                        with httpx.Client(timeout=TIMEOUT, headers=auth_headers()) as client:
                            written = collect_pending(
                                client, store, ledger, batch_log, rows_by_id, args
                            )
                    else:
                        written = run_batch_mode(
                            pending, rows_by_id, store, ledger, batch_log, args
                        )
                print(f"\nWrote {written} new reviews to {reviews_path}")

        # Compact only after the append handle is closed — rewriting the file
        # underneath an open handle corrupts it on Windows.
        ledger_df = ledger.compact()

    print_ledger_summary(ledger_df, expected=len(sample_ids))

    if args.no_wait and batch_log.uncollected():
        print("\nBatches are still in flight; skipping scoring until they are collected.")
        return 0

    return score_and_report(store, paper_df, review_df, set(sample_ids), args)


if __name__ == "__main__":
    raise SystemExit(main())
