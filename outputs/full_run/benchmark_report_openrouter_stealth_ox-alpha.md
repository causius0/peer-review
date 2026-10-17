# Claude Peer-Review Benchmark Report

**Model:** openrouter/stealth/ox-alpha  •  **Papers:** 403  •  **Run (UTC):** 2026-08-25 23:19:43.109788+00:00

## Agreement with human accept/reject
- Decision agreement: 82.6%
- Cohen's kappa: 0.657

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.679 (p=7.79e-56)
- Spearman rho (AI mean rate vs human mean): 0.630 (p=6.53e-46)
- Pearson r (AI mean rate vs human mean): 0.622 (p=1.53e-44)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 81 | 0.852 | 4.64 | 3.66 |
| 2 hard (middle 60%) | 224 | 0.777 | 5.38 | 5.40 |
| 3 easy accept (top 20%) | 98 | 0.918 | 6.11 | 6.91 |
