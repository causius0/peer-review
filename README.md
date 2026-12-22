# Peer-Review Agent — command reference

Benchmarks LLMs as ICLR-2024 peer reviewers against the **Review-5K** dataset
(2715 papers that each carry exactly 4 human reviews). A model reads a paper and
returns a structured review (rating + accept/reject); the run then scores those
predictions against the human ground truth and writes CSV/Markdown reports.

Everything runs from this directory (`single_file/`). Every command below is
copy-pasteable as-is.

---

## 1. Setup (once per machine)

The environment that actually works on this machine is a **miniconda env named
`peer-review`** running **CPython 3.10.19**. Recreate it exactly:

```bash
conda create -n peer-review python=3.10
conda activate peer-review
pip install -r requirements.lock.txt      # pinned, exact — see §2
```

Loose install (resolves fresh versions, may drift from the numbers in `outputs/`):

```bash
conda env create -f environment.yml       # creates "peer-review", pip installs requirements.txt
conda activate peer-review
```

Without conda at all:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt
```

Then create credentials:

```bash
cp .env.example .env                      # then edit .env and fill the keys in
```

`.env` sits next to the scripts and is loaded automatically. `.env` is
gitignored — never commit it.

| Variable | Needed by |
| --- | --- |
| `HF_TOKEN` | **every** command — Review-5K is a gated HF dataset |
| `OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` | only the fetch phase (downloading PDFs) |
| `ANTHROPIC_API_KEY` | `peer_review_2.py`, `peer_review_batch.py`. For `peer_review_batch.py` you can instead sign in once with `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`; `python preflight.py` confirms either works without spending anything |
| `OPENROUTER_API_KEY` | `openrouter_review.py` |

---

## 2. Exact environment (what is installed right now)

Captured 2026-09-05 from the working `peer-review` env on Windows 11 /
miniconda3. `requirements.lock.txt` pins **111 packages** and is the file to
install from when a fresh machine behaves differently from this one.

It is **not** a raw `pip freeze`. It is the dependency closure of
`requirements.txt` resolved against that env, so it leaves out packages that are
installed here but that nothing in this project uses:

- `pipx`, `userpath`, `argcomplete` — pipx tooling that leaked into the env.
- `datasets`, `dill`, `multiprocess`, `xxhash`, `pyarrow-hotfix` — the
  `datasets` library and its deps, left from an earlier approach. The loader
  reads the dataset with `pandas.read_json("hf://…")`, which needs only
  `huggingface-hub` + `fsspec`.
- `duckdb`, `chardet`, `pypdf` — unreferenced. `markitdown[pdf]` parses PDFs
  through `pdfminer-six` + `pdfplumber`, not `pypdf`.

Going the other way, `pyarrow` **is** required — `DataFrame.to_parquet` writes
the `.parquet` outputs and pandas does not declare it — so it is now listed in
`requirements.txt` as a direct dependency.

**Interpreter and conda-provided base** (not in the pip lockfile; `conda create
-n peer-review python=3.10` supplies these):

| Package | Version |
| --- | --- |
| python | 3.10.19 |
| pip | 26.0.1 |
| setuptools | 80.10.2 |
| wheel | 0.46.3 |
| sqlite | 3.51.1 |
| openssl | 3.5.5 |
| ca-certificates | 2025.12.2 |
| bzip2 / libffi / xz / zlib / tk | 1.0.8 / 3.4.4 / 5.8.2 / 1.3.1 / 8.6.15 |
| vc14_runtime / vs2015_runtime | 14.44.35208 (Windows only) |

**Direct dependencies** — the packages `requirements.txt` names, at the versions
this machine runs:

| Package | Version | Used for |
| --- | --- | --- |
| `anthropic` | **1.0.0** | Claude Messages + Batches API (`peer_review_batch.py`) |
| `pydantic-ai-slim[anthropic]` | **2.33.0** | the typed review Agent in `peer_review_2.py` |
| `pydantic` | **2.12.5** | the `ReviewOutput` schema (`pydantic-core` 2.41.5) |
| `httpx` | **0.28.1** | raw HTTP to OpenRouter (`openrouter_review.py`) |
| `openreview-py` | **1.58.1** | fetching ICLR PDFs (`--mode fetch`) |
| `markitdown` | **0.1.7** | PDF → Markdown conversion |
| `huggingface-hub` | **1.6.0** | authenticating to the gated Review-5K dataset |
| `pandas` | **2.3.3** | dataset handling and every output frame |
| `numpy` | **2.2.6** | numerics |
| `scikit-learn` | **1.7.2** | classification metrics |
| `scipy` | **1.15.3** | correlations |
| `statsmodels` | **0.14.6** | regression in the report |
| `python-dotenv` | **1.2.2** | loading `.env` |
| `pyarrow` | **23.0.1** | writes the `.parquet` outputs |

**Notable transitive pins** (these are the ones that break things when they
drift):

| Package | Version | Pulled in by | Note |
| --- | --- | --- | --- |
| `pdfminer-six` | 20260107 | `markitdown[pdf]` | the PDF backend |
| `pdfplumber` / `pypdfium2` | 0.11.10 / 5.13.0 | `markitdown[pdf]` | PDF parsing stack |
| `magika` / `onnxruntime` | 0.6.3 / 1.20.1 | `markitdown` | file-type detection. **Core deps, not optional** — and by far the heaviest install here |
| `fsspec` | 2023.10.0 | `huggingface-hub` | the `hf://` URL in the loader depends on it |
| `openai` / `litellm` / `tiktoken` | 2.26.0 / 1.76.1 / 0.12.0 | `openreview-py` | unavoidable, never used by this code |
| `urllib3` | 1.25.11 | `openreview-py` | pinned old — the reason the env resists upgrades |
| `pydantic-core` | 2.41.5 | `pydantic` | must match `pydantic` |
| `pydantic-graph` | 2.33.0 | `pydantic-ai-slim` | must match `pydantic-ai-slim` |

After changing dependencies, regenerate the lockfile — as the closure, not a
raw freeze, or the pipx/`datasets` leftovers come back:

```bash
conda activate peer-review
pip install -r requirements.txt          # apply the change
pip freeze > requirements.lock.txt       # then hand-drop the packages listed above
```

Check what a machine has right now:

```bash
conda list -n peer-review                 # everything, conda + pip
python -c "import anthropic, pydantic, pandas; print(anthropic.__version__, pydantic.VERSION, pandas.__version__)"
```

---

## 3. The three scripts, and which one to use

| Script | Use it for | Provider | Fetches PDFs? |
| --- | --- | --- | --- |
| `peer_review_2.py` | the original, simple, small-scale runner. Reference implementation — **do not modify**; the other two import the prompt, schema, store and metrics from it | Anthropic (live calls) | yes, every run |
| `peer_review_batch.py` | the full-scale production runner: Batch API, resumable, run-locked, and the **only** script that downloads papers | Anthropic (Batch API) | yes (`--mode fetch`) |
| `openrouter_review.py` | reviewing the already-downloaded cache with any non-Anthropic model | OpenRouter | **never** — read-only on the cache |

There is exactly one prompt and one parser in the repo, defined in
`peer_review_2.py` and reused by the other two.

---

## 4. The normal workflow

Fetching and reviewing are **separate phases** because OpenReview rate-limits
PDF downloads to roughly **26 per hour per account** — the full 2715 papers take
several days — while the Batch APIs finish in hours. Do the download once, then
review the cache as many times as you like, with as many models as you like.

```bash
# Phase 1 — download every paper into .paper_cache/ (days; restartable; no LLM spend)
python peer_review_batch.py --n-papers 2715 --mode fetch

# Phase 2 — review the cache with Claude (hours; never touches OpenReview)
python peer_review_batch.py --n-papers 2715 --cache-only

# Phase 2, alternative — review the same cache with any OpenRouter model
python openrouter_review.py --model openai/gpt-4.1-mini
```

Phase 1 is resumable: kill it, rerun the identical command, and it picks up from
what is already on disk. Phase 2 with `--cache-only` opens no OpenReview
connection, so **phase 1 and phase 2 can run at the same time** — phase 2
reviews whatever phase 1 has already landed.

> The cache in this repo is already full (2715/2715 papers, ~240 MB). Phase 1 is
> only needed on a fresh machine, or after deleting `.paper_cache/`.

---

## 5. Command reference

### 5.1 `peer_review_batch.py` — full-scale Claude runner

```bash
python peer_review_batch.py [options]
```

**The commands you actually run:**

```bash
# Download papers only, and stop. Needs OPENREVIEW_* + HF_TOKEN. No LLM spend.
python peer_review_batch.py --n-papers 2715 --mode fetch

# Review the whole cached set through the Batch API (50% cheaper). ~$18 on Haiku 4.5.
python peer_review_batch.py --n-papers 2715 --cache-only

# Quick pilot: 3 papers, one live call each, immediate answers. Fetches on demand.
python peer_review_batch.py --n-papers 3 --mode live

# Default: batch mode, 5 papers, fetches anything not cached.
python peer_review_batch.py --n-papers 5

# Regenerate metrics/reports from reviews already on disk. Sends no requests, costs nothing.
python peer_review_batch.py --n-papers 2715 --score-only

# Different model, same everything else.
python peer_review_batch.py --n-papers 2715 --cache-only --model claude-opus-5
```

**Options**

| Flag | Default | What it does |
| --- | --- | --- |
| `--n-papers N` | `5` | how many papers to sample from the 2715. The sample is drawn with `--seed`, so the same `--n-papers`/`--seed` pair always selects the same papers |
| `--model ID` | `claude-haiku-4-5-20251001` | Claude model id. Also names every output file (`/` → `_`) |
| `--seed N` | `42` | sampling `random_state`. **Change it and you get a different paper sample**, which will not resume against existing outputs |
| `--split {train,test}` | `train` | Review-5K split to sample papers from; test outputs (reviews, ledger, lock) get a `_test` slug suffix so they never mix with the train run |
| `--mode {batch,live,fetch}` | `batch` | `batch` = Messages Batches API, 50% cheaper, no per-request rate limiting; `live` = one call per paper, answers immediately, good for pilots; `fetch` = download papers to the cache and exit without reviewing anything |
| `--cache-only` | off | review only papers already in `--cache-dir`; never contact OpenReview at all. Papers not yet cached are skipped (and reported), not fetched |
| `--score-only` | off | skip reviewing entirely and score whatever reviews are already on disk. The report then covers only those papers — still an unbiased subsample, just at smaller *n* |
| `--only-unreviewed` | off | fetch mode only: download just the papers `--model` has not reviewed yet, per `paper_status_<model>.csv` in `--out-dir`. Lets a machine with the run's outputs but no cache fetch hours of papers instead of days |
| `--fetch-rate F` | `25.0` | fetch mode only: OpenReview requests per hour. The observed account cap is ~26/h; a 429 is still handled, this just avoids provoking one |
| `--batch-size N` | `500` | papers fetched and submitted per batch; bounds how much paper text is resident at once |
| `--poll-interval S` | `30.0` | seconds between batch-status polls |
| `--max-output-tokens N` | `2048` | `max_tokens` per review |
| `--concurrency N` | `4` | live mode only: in-flight requests |
| `--retry-wait S` | `10.0` | base backoff after a retryable error with no `retry-after` header |
| `--max-attempts N` | `5` | attempts per API call before giving up on a paper |
| `--no-trim` | off | keep the bibliography and appendix. Roughly **doubles** input tokens and cost; by default each paper is cut at its bibliography |
| `--max-chars N` | `0` (no cap) | hard character cap per paper, applied after trimming |
| `--out-dir PATH` | `./outputs` | where CSVs, reports and the resume ledger go |
| `--cache-dir PATH` | `./.paper_cache` | converted paper Markdown, kept across runs (~90 KB/paper, ~240 MB for all 2715). Pass `""` to disable caching — which makes `--mode fetch` and `--cache-only` meaningless |

### 5.2 `openrouter_review.py` — review the cache with any OpenRouter model

Reads the cache filled by `peer_review_batch.py --mode fetch` and reviews every
paper in it. It never contacts OpenReview, never downloads a PDF and never
writes to the cache. The sample is simply "every cached paper", so there is no
`--n-papers`/`--seed` here — use `--limit` instead.

```bash
python openrouter_review.py [options]
```

**The commands you actually run:**

```bash
# See what would run and what it would cost. Sends no requests, spends nothing. Do this first.
python openrouter_review.py --model openai/gpt-4.1-mini --dry-run

# List OpenRouter models that support structured outputs, then exit.
python openrouter_review.py --list-models

# Submit and wait (default): OpenRouter Batch API, ~50% cheaper, up to a 24h window.
python openrouter_review.py --model openai/gpt-4.1-mini

# Submit everything and walk away without polling...
python openrouter_review.py --model openai/gpt-4.1-mini --no-wait
# ...then collect the results later, or after a crash. Re-collects instead of re-paying.
python openrouter_review.py --model openai/gpt-4.1-mini --mode collect

# Quick pilot: 5 papers, per-paper calls, immediate answers.
python openrouter_review.py --model openai/gpt-4.1-mini --mode live --limit 5

# A model without json_schema support needs this, or provider routing finds no endpoint and 404s.
python openrouter_review.py --model some/model --mode live --limit 5 --no-structured
```

**Options**

| Flag | Default | What it does |
| --- | --- | --- |
| `--model SLUG` | `stealth/ox-alpha` | OpenRouter model slug. Recorded as `openrouter/<slug>`, so an OpenRouter run of a model is never confused with a direct-API run of the same model in `benchmark_metrics.csv` |
| `--mode {batch,live,collect}` | `batch` | `batch` = OpenRouter Batch API (~50% cheaper, up to 24h); `live` = per-paper calls; `collect` = send nothing new, only drain batches an earlier run submitted |
| `--no-wait` | off | batch mode: submit every chunk and exit without polling. Scoring is skipped while batches are in flight; finish with `--mode collect` |
| `--limit N` | `0` (all) | review at most N cached papers, lowest ids first |
| `--split {train,test}` | `train` | Review-5K split to review; test outputs get a `_test` slug suffix |
| `--batch-size N` | `100` | papers per batch submission (and per live-mode chunk). Results come back inline and all-or-nothing, so this bounds both the POST body and how much work one failure re-queues |
| `--poll-interval S` | `60.0` | seconds between batch-status polls |
| `--max-output-tokens N` | `16384` | `max_tokens` per review. Headroom is free — you pay for tokens generated, not reserved — and reasoning models spend this same budget thinking before emitting JSON, so a tight value shows up as `truncated` in the ledger |
| `--concurrency N` | `4` | live mode only: in-flight requests |
| `--retry-wait S` | `10.0` | base backoff after a retryable error with no `retry-after` header |
| `--max-attempts N` | `5` | attempts per HTTP call before giving up |
| `--no-structured` | off | drop `response_format` and rely on the prompt alone for JSON. Required for models without structured-output support |
| `--no-require-parameters` | off | allow routing to providers that ignore `response_format`. Widens availability, weakens the schema guarantee |
| `--trim` | off | cut each paper at its bibliography (roughly halves input tokens). **Off by default here** — unlike `peer_review_batch.py`, this script sends the whole document |
| `--max-chars N` | `0` (no cap) | hard character cap per paper, applied after any `--trim` |
| `--dry-run` | off | print the sample and the cost estimate, then stop before any request is sent |
| `--list-models` | off | print OpenRouter models with structured-output support, then exit |
| `--out-dir PATH` | `./outputs` | where CSVs, reports and the resume ledger go |
| `--cache-dir PATH` | `./.paper_cache` | the cache filled by the fetch phase; **read-only** here |

### 5.3 `peer_review_2.py` — the original small-scale runner

The reference implementation. Simple live calls, re-fetches papers every run by
default, no run lock, no status ledger. Useful for a quick sanity check; use
`peer_review_batch.py` for anything real.

```bash
python peer_review_2.py --n-papers 3
python peer_review_2.py --n-papers 50 --model claude-haiku-4-5-20251001
```

**Options**

| Flag | Default | What it does |
| --- | --- | --- |
| `--n-papers N` | `3` | how many papers to review |
| `--model ID` | `claude-haiku-4-5-20251001` | Claude model id |
| `--seed N` | `42` | sampling `random_state` |
| `--concurrency N` | `2` | max in-flight review requests |
| `--batch-size N` | `20` | papers fetched, reviewed, then discarded per batch; bounds resident paper text |
| `--sleep S` | `0.0` | fixed pause after each review, on top of the automatic rate-limit retries |
| `--retry-wait S` | `10.0` | base backoff when the server sends no `retry-after`; doubles per consecutive failure, capped at 60s |
| `--max-attempts N` | `5` | attempts per paper before skipping it |
| `--max-chars N` | `0` (no limit) | truncate paper text to bound cost |
| `--out-dir PATH` | `./outputs` | directory for CSVs and reports |
| `--cache-dir PATH` | *(none)* | optional dir to keep converted Markdown across runs. Off by default — for a single pass, re-downloading beats the disk I/O |

### 5.4 Finishing the paper's runs, and producing its numbers

Only models that reviewed **every** paper of a split enter the paper. On the
train split that is currently five OpenRouter models; Claude Haiku 4.5 is
215 papers short (2,500/2,715) and the test split has no complete run.

```bash
# 0. Check credentials, dataset access, cache coverage and progress. Sends no billed requests.
python preflight.py

# 1a. Only on a machine without .paper_cache/: download just the 215 papers Haiku
#     still needs (~9 h at OpenReview's rate limit; needs OPENREVIEW_* in .env).
python peer_review_batch.py --n-papers 2715 --seed 42 --mode fetch --only-unreviewed --out-dir outputs/full_run

# 1. Finish Haiku on train: reviews only the 215 missing papers (~$1.50, batch).
#    The existing 2,500 reviews live in outputs/full_run, so the run must resume there.
python peer_review_batch.py --n-papers 2715 --seed 42 --cache-only --out-dir outputs/full_run

# 2. Test split: download its papers (OpenReview, ~25 papers/hour, restartable)...
python peer_review_batch.py --split test --n-papers N_TEST --mode fetch
# ...then review them with Haiku (N_TEST is printed by preflight.py).
python peer_review_batch.py --split test --n-papers N_TEST --seed 42 --cache-only

# 3. Score and plot. Neither sends any request.
python rescore.py
python rescore.py --split test --expected-papers N_TEST
python make_figures.py
python make_figures.py --split test
```

**`rescore.py`** — the paper's numbers. Central comparison: each model against a
single human reviewer on the *same* target (the other three reviewers,
leave-one-out), with paired bootstrap CIs for the difference. Writes
`outputs/rescore_summary[_test].csv`, `outputs/rescore_report[_test].md` and the
LaTeX table `outputs/rescore_table[_test].tex`.

| Flag | Default | What it does |
| --- | --- | --- |
| `--split {train,test}` | `train` | which split's runs to score |
| `--expected-papers N` | `2715` (train) | papers a run must cover to be included; required for `test` |
| `--bootstrap N` | `1000` | bootstrap resamples over papers |
| `--seed N` | `42` | bootstrap seed |
| `--repo-root PATH` | script dir | where `outputs/` is searched |
| `--out-dir PATH` | `./outputs` | where the summary, report and table go |

**`make_figures.py`** — figures 1-3 as vector PDF + 300-dpi PNG, read from
`rescore.py`'s output (run it first). Typeset in Fira Sans, bundled under
`figures/fonts/` (SIL Open Font License).

| Flag | Default | What it does |
| --- | --- | --- |
| `--split {train,test}` | `train` | which split's results to plot |
| `--out-dir PATH` | `./figures` | output directory (`figures/test/` for the test split) |

---

## 6. Resuming, and what is written where

Every long run is safe to interrupt. **Rerun the identical command to resume** —
each review is fsynced the moment it lands, so at most the in-flight requests are
lost, and a rerun skips whatever already succeeded.

Files that drive resumption. `<slug>` is the model id with `/` replaced by `_`
(e.g. `claude-haiku-4-5-20251001`, `openrouter_openai_gpt-4.1-mini`):

| File | Role |
| --- | --- |
| `outputs/reviews_<slug>.jsonl` | the checkpoint. One JSON review per line, fsynced on write. **Delete it to start that model over from scratch** |
| `outputs/paper_status_<slug>.csv` | the ledger: `REVIEWED` or `FAILED` + a reason for every paper. `FAILED` papers are retried on the next run; nothing is dropped silently |
| `outputs/fetch_status.csv` | the same idea for the download phase. Permanent failures (404s) are recorded so they are not retried forever |
| `outputs/batches_<slug>.jsonl` | submitted batches, logged *before* polling starts, so a crash between submission and collection re-collects the batch instead of paying for it twice |

Results:

| File | Contents |
| --- | --- |
| `outputs/benchmark_metrics.csv` | one row per model — the cross-model comparison table |
| `outputs/benchmark_report_<slug>.md` | the human-readable report for one model |
| `outputs/tier_breakdown_<slug>.csv` | metrics broken down by rating tier |
| `outputs/claude_reviews_<slug>.csv` / `.parquet` | per-paper reviews from `peer_review_2.py` / `peer_review_batch.py` |
| `outputs/reviews_<slug>.csv` / `.parquet` | per-paper reviews from `openrouter_review.py` |
| `.paper_cache/*.md` | converted paper Markdown, one file per paper, named by a hash of the paper id. Gitignored — large, regenerable, and slow to re-fetch |

Paper text never reaches the output CSVs; only the AI reviews are persisted.

---

## 7. Rules and gotchas

- **Never run two scripts against the same model at once.** They append to the
  same `outputs/reviews_<slug>.jsonl` and the duplicated rows double-count in the
  metrics. `peer_review_batch.py` and `openrouter_review.py` take a lock file to
  prevent it, but `peer_review_2.py` is deliberately unlocked — do not point it at
  a model another script is running.
- **Stale lock files.** A killed run leaves `outputs/.lock_<slug>` (or
  `outputs/.lock_fetch`) behind, and the next run refuses to start. Confirm
  nothing is actually running, then delete that one file:
  ```bash
  rm outputs/.lock_<slug>
  ```
- **`--seed` and `--n-papers` define the sample.** Changing either selects
  different papers, so a resume against existing outputs will not line up.
  Keep them fixed for the life of a run.
- **`peer_review_2.py` is imported, not modified.** `peer_review_batch.py` and
  `openrouter_review.py` both pull its prompt, `ReviewOutput` schema, review
  store and metric functions. Editing it changes every benchmark number in the
  repo; editing the prompt invalidates already-collected reviews.
- **Cost before spending.** `openrouter_review.py --dry-run` prints the estimate
  and sends nothing. `peer_review_batch.py` prints an estimate before the review
  phase. Batch mode is ~50% of live mode's price on both providers.
- **Only `peer_review_batch.py --mode fetch` downloads papers.**
  `openrouter_review.py` exits with instructions if the cache is missing.
- **Pin the environment before comparing numbers.** Install from
  `requirements.lock.txt`, not `requirements.txt`, if results from another
  machine need to line up with the ones already in `outputs/`.
