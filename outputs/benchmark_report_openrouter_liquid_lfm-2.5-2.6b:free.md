# Claude Peer-Review Benchmark Report

**Model:** openrouter/liquid/lfm-2.5-2.6b:free  •  **Papers:** 2715  •  **Run (UTC):** 2026-09-15 18:49:31.136851+00:00

## Agreement with human accept/reject
- Decision agreement: 51.3%
- Cohen's kappa: 0.142

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.275 (p=2.16e-48)
- Spearman rho (AI mean rate vs human mean): 0.217 (p=3.52e-30)
- Pearson r (AI mean rate vs human mean): 0.104 (p=4.95e-08)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.421 | 6.55 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.428 | 7.14 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.837 | 7.38 | 6.94 |
