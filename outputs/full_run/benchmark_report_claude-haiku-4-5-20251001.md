# Claude Peer-Review Benchmark Report

**Model:** claude-haiku-4-5-20251001  •  **Papers:** 2715  •  **Run (UTC):** 2026-12-23 02:15:21.001313+00:00

## Agreement with human accept/reject
- Decision agreement: 61.9%
- Cohen's kappa: 0.325

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.592 (p=3.32e-256)
- Spearman rho (AI mean rate vs human mean): 0.590 (p=7.13e-255)
- Pearson r (AI mean rate vs human mean): 0.598 (p=1.37e-262)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.599 | 5.33 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.507 | 6.46 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.950 | 7.34 | 6.94 |
