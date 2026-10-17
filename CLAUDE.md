# CLAUDE.md

Read `README.md` first — it is the full command reference (every flag of every
script, what each one does, what each output file is for, and the exact package
versions). This file is only the short version plus the rules that are easy to
break.

## What this is

An LLM-as-peer-reviewer benchmark on the ICLR-2024 **Review-5K** dataset (2715
papers, each with exactly 4 human reviews). A model reviews a paper; the run
scores its rating and accept/reject call against the human ground truth.

## Environment

Miniconda env **`peer-review`**, CPython **3.10.19**. Activate before running
anything:

```bash
conda activate peer-review
```

Exact pinned versions are in `requirements.lock.txt` — 111 packages, the
dependency closure of `requirements.txt` rather than a raw `pip freeze`, so it
excludes the pipx tooling and the unused `datasets` stack that are installed in
that env. README §2 explains what was left out and why. Key pins: `anthropic`
1.0.0, `pydantic-ai-slim` 2.33.0, `pydantic` 2.12.5, `httpx` 0.28.1,
`openreview-py` 1.58.1, `markitdown` 0.1.7, `pandas` 2.3.3, `pyarrow` 23.0.1.

`urllib3` is held at 1.25.11 by `openreview-py`; that is why the env resists
upgrades. `pyarrow` is a real direct dependency (`to_parquet`) that pandas does
not declare.

Credentials live in `.env` next to the scripts, loaded automatically:
`HF_TOKEN` (always), `OPENREVIEW_USERNAME`/`OPENREVIEW_PASSWORD` (fetch only),
`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`. Never commit `.env`.

## The three scripts

- `peer_review_2.py` — original small-scale runner. **Reference implementation:
  do not modify.** The other two import its prompt, `ReviewOutput` schema,
  review store and metric functions.
- `peer_review_batch.py` — the production runner (Anthropic Batch API,
  resumable, run-locked). **The only script that downloads papers.**
- `openrouter_review.py` — reviews the already-downloaded cache with any
  OpenRouter model. Never touches OpenReview; read-only on the cache.

## The four commands that matter

```bash
# Download papers into .paper_cache/ — days, restartable, no LLM spend.
python peer_review_batch.py --n-papers 2715 --mode fetch

# Review the cache with Claude — hours, never contacts OpenReview.
python peer_review_batch.py --n-papers 2715 --cache-only

# Review the same cache with an OpenRouter model. --dry-run first: costs nothing.
python openrouter_review.py --model openai/gpt-4.1-mini --dry-run
python openrouter_review.py --model openai/gpt-4.1-mini

# Rebuild reports from reviews already on disk. Sends no requests.
python peer_review_batch.py --n-papers 2715 --score-only
```

The cache in this repo is already full (2715/2715, ~240 MB), so the fetch phase
is only needed on a fresh machine.

## Rules

1. **Do not edit `peer_review_2.py`'s prompt, schema or metrics.** Every
   benchmark number in `outputs/` was produced with them; changing the prompt
   invalidates all already-collected reviews.
2. **One script per model at a time.** They append to the same
   `outputs/reviews_<slug>.jsonl`; duplicates double-count in the metrics. The
   two newer scripts take a lock file; `peer_review_2.py` does not.
3. **To resume, rerun the identical command.** Reviews are fsynced as they land
   and `outputs/paper_status_<slug>.csv` records REVIEWED/FAILED per paper.
   Never delete the ledger or the JSONL to "clean up" — that discards completed
   work and re-spends money.
4. **`--seed` and `--n-papers` define which papers are sampled.** Changing
   either produces a different sample that will not line up with existing
   outputs. Keep them fixed for the life of a run.
5. **Estimate before spending.** `--dry-run` (OpenRouter) sends nothing; batch
   mode is ~50% of live mode's price on both providers.
6. **A killed run leaves `outputs/.lock_<slug>`** and blocks the next start.
   Verify nothing is running, then delete that single file.

## Regenerating the docs

After changing any script's flags, update `README.md`'s option tables. After
changing dependencies:

```bash
conda activate peer-review && pip freeze > requirements.lock.txt
```
