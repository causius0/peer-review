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

**Primary comparison: model vs. a single human reviewer (leave-one-out).**
Scoring a model against the 4-reviewer majority and comparing that with the
reviewers' agreement with each other (Fleiss' κ) compares different
quantities: a majority of four is a less noisy target than any one reviewer,
so the model gets an easier target than the human it is compared with. The
paper's comparison instead gives both sides an identical target. For each
paper and each reviewer *i*:

- target decision = accept if ≥ 2 of the *other three* reviewers rate ≥ 6;
  target rating = mean of the other three ratings;
- the held-out human is scored with their own rating (decision: rating ≥ 6);
- the model is scored with its mean simulated rating (decision: mean ≥ 6);

and each score is averaged over the four hold-outs. The difference
model − human is like-for-like; its 95% CI is a paired percentile bootstrap
over papers (same resamples for the human and every model). The secondary
metrics below are kept for continuity.

AI side: `ai_mean_rate` = mean of the four simulated ratings,
`ai_score_decision = ai_mean_rate ≥ 6`. Robustness: using only the model's
first rating (a single integer, like a human's) changes Haiku's LOO ρ from
0.565 to 0.558, so the model's finer-grained score does not explain its
advantage on ratings.

**Frozen analysis.** The scoring code is frozen at commit `26c35dc`
(tag `rescore-v1`). Every model added later is scored with that
`rescore.py` unchanged; any change to the analysis gets a new tag and is
reported as such.

## 4. Human references

- **Single held-out reviewer** (primary, §3): κ ≈ 0.35, ρ ≈ 0.45 on the full
  train split.
- **Fleiss' κ** across the 4 reviewers binarized at ≥ 6
  (`human_upper_bound()` in `peer_review_2.py`): ≈ 0.295; unanimous papers
  ≈ 36.9%; mean reviewer-score SD ≈ 1.04. Reported, not used as a ceiling.

## 5. Metrics

Per model (`rescore.py` → `outputs/rescore_summary[_test].csv`,
`rescore_report[_test].md`, `rescore_table[_test].tex`):

- **κ (LOO)** and **Δκ vs. the single human** — accept/reject agreement (primary).
- **ρ (LOO)** and **Δρ vs. the single human** — Spearman rank agreement of ratings (primary).
- **Leniency** — mean(model mean rating − human mean rating); and model accept rate.
- Secondary: κ vs. the 4-reviewer score majority (≥ 3 of 4 at ≥ 6, 2-2 is
  reject), κ vs. the ICLR meta-decision, ρ vs. the 4-reviewer mean.
- 95% percentile bootstrap CIs over papers (1,000 resamples, seed 42).

### Which runs are included

Only runs that reviewed **every** paper of the split are scored (2,715 on
train), so every model is evaluated on the identical paper set and no
intersection is needed. Partial runs are listed in the report and excluded:
Claude Haiku 4.5 (2,500 — being completed), dots-3 (2,713), ox-alpha (403),
GLM-5.2 (partial). The test split is scored separately (`--split test`).

## 6. Known limitations (read before quoting numbers)

1. **No reliability measurement.** One sample per model per paper; self-
   consistency (N independent calls, ICC / decision flip-rate vs. the humans')
   is not yet measured. The simulated four raters (§2) are not a substitute.
2. **Contamination is unprobed.** Review-5K is public and post-dates every
   model tested; models may have memorized papers, reviews, or outcomes. No
   recall probe has been run. This matters most for `stealth/ox-alpha`
   (opaque provenance, non-random 403-paper subset, best scores).
3. **Text-only inputs** (§1) handicap figure/table-heavy papers.
4. **Test split pending.** Review-5K has a test split; the Haiku run on it is set up (README §5.4) but not yet run.
5. **Free-tier OpenRouter models are uncontrolled** (quantization, provider
   routing, `--no-structured` fallbacks).
6. **ox-alpha is excluded** from the paper (n=403, non-random subset, opaque provenance).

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
