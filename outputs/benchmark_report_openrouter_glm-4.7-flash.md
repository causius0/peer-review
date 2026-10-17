# Claude Peer-Review Benchmark Report

**Model:** openrouter/glm-4.7-flash  •  **Papers:** 2715  •  **Run (UTC):** 2026-09-17 23:34:31.707898+00:00

## Agreement with human accept/reject
- Decision agreement: 49.9%
- Cohen's kappa: 0.140

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.355 (p=3.03e-81)
- Spearman rho (AI mean rate vs human mean): 0.396 (p=1.6e-102)
- Pearson r (AI mean rate vs human mean): 0.418 (p=2.45e-115)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.410 | 5.28 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.388 | 6.45 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.891 | 6.88 | 6.94 |
