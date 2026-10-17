# Claude Peer-Review Benchmark Report

**Model:** openrouter/minimax/minimax-m2.7:free  •  **Papers:** 2715  •  **Run (UTC):** 2026-09-06 12:09:00.025326+00:00

## Agreement with human accept/reject
- Decision agreement: 54.7%
- Cohen's kappa: 0.204

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.422 (p=8.07e-118)
- Spearman rho (AI mean rate vs human mean): 0.447 (p=7.96e-134)
- Pearson r (AI mean rate vs human mean): 0.483 (p=7.57e-159)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.498 | 5.29 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.441 | 6.02 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.885 | 6.39 | 6.94 |
