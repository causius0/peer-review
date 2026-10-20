# Methods

What this benchmark measures and exactly how. Canonical definitions live in
code — `peer_review_2.py` for the original runners, `rescore.py` for the
post-hoc rescoring — and this document describes them without requiring you to
read either. Command-line usage is in `README.md`; this file is only science.

## 1. Task and dataset

**Benchmark:** LLMs as ICLR-2024 peer reviewers, scored against human reviews.

**Dataset:** [Review-5K](https://huggingface.co/datasets/WestlakeNLP/Review-5K)
(gated; `HF_TOKEN` required), 2,715 ICLR-2024 submissions, each with exactly 4
human reviews. Loader: `load_review_5k()` in `peer_review_2.py`. Per paper we
use the full text (OpenReview PDF → Markdown via `markitdown`, trimmed at the
bibliography by default), the 4 human overall ratings (`human_rates`), and the
paper's actual meta-decision (`human_decision`, parsed as "Accept*" → accept).

**Inputs are degraded by design (known limitation):** models see text-only
Markdown — figures, tables, and everything after the bibliography are gone.
`--no-trim` keeps the bibliography/appendix at ~2× input cost. Any deficit
relative to humans is partly an artifact of this; humans reviewed the real
papers.

## 2. The reviewer prompt and output schema

One prompt and one schema for every model, defined in `peer_review_2.py`
(`ICLR_SYSTEM_PROMPT`, `ReviewOutput`) and imported unchanged by both
production runners. Key content: a pre-review calibration section (ICLR 2024
accepts ~31%; oral ≈ top 2%, spotlight ≈ top 5%, poster ≈ next 25%), a
verification checklist, and a fixed JSON output:

```json
{
  "tier": "Reject | Accept (poster) | Accept (spotlight) | Accept (oral)",
  "decision": true | false,
  "acceptance_probability": "<int 0-100>",
  "rates": ["<four ints, 1-10>"],
  "confidence": "Low | Medium | High",
  "major_concerns": ["<...>"],
  "comments": "<...>"
}
```

**Caveat (documented, unfixed):** the four `rates` come from a *single* model
call ("simulate four reviewers"). They are not independent raters and their
spread is not inter-rater variance. Only their mean is used in scoring.
Genuine reliability measurement (N independent calls, ICC vs. the humans')
is future work — see §6.

## 3. Decision and rating targets

Two human targets exist and are **not interchangeable**:

| target | definition | what it captures |
|---|---|---|
| **meta-decision** | the paper's actual ICLR outcome (`human_decision`) | AC verdict after rebuttals — noisier, multi-causal |
| **score-majority** | ≥3 of 4 human ratings ≥ 6 (`ACCEPT_THRESHOLD`); a 2-2 tie counts as reject | what the 4 reviewers themselves concluded |

**Primary target: score-majority.** The inter-reviewer ceiling (§4) is
computed on reviewer scores, so the AI must be scored against the same
quantity for the ceiling comparison to be valid. The runners' original
meta-decision kappa is retained as a secondary metric — it is the better
number if you care about predicting final outcomes, and it is *not* comparable
to the ceiling.

AI side, same threshold: `ai_score_decision = mean(simulated rates) ≥ 6`;
`ai_mean_rate` is the rating point estimate.

## 4. Human ceiling

Fleiss' kappa across the 4 human reviewers with each rating binarized at ≥ 6
(`human_upper_bound()` in `peer_review_2.py`), computed **on the same paper
set as the model being scored** (`rescore.py` reports it per row). Dataset
wide it is ≈ 0.295, unanimous papers ≈ 36.9%, mean reviewer-score SD ≈ 1.04.
Kappa is prevalence-sensitive: raw agreement (reported alongside) is
misleading against the ~38% accept base rate.

## 5. Metrics

Per model and paper set (`rescore.py` writes `outputs/rescore_summary.csv` +
`outputs/rescore_report.md`):

- **Cohen's κ, AI vs. score-majority** (primary) and **AI vs. meta-decision**
  (secondary), each with raw agreement.
- **Spearman ρ** of `ai_mean_rate` vs. `human_mean_rate` (monotone rating
  agreement; unaffected by the systematic leniency offset below).
- **Leniency:** mean(`ai_mean_rate − human_mean_rate`). Every model tested
  except ox-alpha is lenient (+0.5 to +1.7); minimax-m3 is strict (−1.4).
  Consistent with the documented optimism bias of LLM reviewers
  (SoundnessBench, arXiv:2605.30329).
- **95% percentile bootstrap CIs** for κ and ρ (resampling papers; 1,000
  resamples, seed 42 by default).

### Sampling and the controlled comparison

The live runners do not share a paper set: `peer_review_batch.py` samples
`--n-papers` with `--seed` (Haiku: 2,500 papers), `openrouter_review.py`
reviews every cached paper (2,715) and its stealth/ox-alpha run covered the
first 403 cached ids. Because of that, cross-model numbers are only compared
on the **common set**: the intersection of paper ids across all runs with
≥ 100 papers (403 papers, 8 models). `rescore.py` reports both scopes —
`full` (each model on its own run) and `common` (controlled) — and `common`
is the ranking that counts.

## 6. Known limitations (read before quoting numbers)

1. **No reliability measurement.** One sample per model per paper; self-
   consistency (N independent calls, ICC / decision flip-rate vs. the humans')
   is not yet measured. The simulated four raters (§2) are not a substitute.
2. **Contamination is unprobed.** Review-5K is public and post-dates every
   model tested; models may have memorized papers, reviews, or outcomes. No
   recall probe has been run. This matters most for `stealth/ox-alpha`
   (opaque provenance, non-random 403-paper subset, best scores).
3. **Text-only inputs** (§1) handicap figure/table-heavy papers.
4. **Train split only.** Review-5K has a test split; nothing has scored it.
5. **Free-tier OpenRouter models are uncontrolled** (quantization, provider
   routing, `--no-structured` fallbacks).
6. **Headline ox-alpha numbers are preliminary:** n=403, non-random subset.

## 7. Pointers

| artifact | location |
|---|---|
| prompt + schema + metrics (canonical) | `peer_review_2.py` |
| production Claude runner | `peer_review_batch.py` |
| OpenRouter runner | `openrouter_review.py` |
| post-hoc rescoring (primary numbers) | `rescore.py` |
| per-review data | `outputs/reviews_*.csv|jsonl|parquet`, `outputs/claude_reviews_*.csv` |
| controlled results + CIs | `outputs/rescore_report.md`, `outputs/rescore_summary.csv` |
| run history (append-only, mixed n) | `outputs/benchmark_metrics.csv` |
| figures | `figures/` via `make_figures.py` |

Related literature: Liang et al. (arXiv:2310.01783) — GPT-4 feedback vs.
human reviewers at scale; SEA (2407.12857), DeepReview (2503.08569),
CycleResearcher (2411.00816, also built on Review-5K), AgentReview
(2406.12708), ReviewerGPT (2306.00622), GEM (2411.07127), SoundnessBench
(2605.30329).
