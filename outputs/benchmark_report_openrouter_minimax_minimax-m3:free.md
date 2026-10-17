# Claude Peer-Review Benchmark Report

**Model:** openrouter/minimax/minimax-m3:free  •  **Papers:** 2715  •  **Run (UTC):** 2026-09-07 16:50:48.151717+00:00

## Agreement with human accept/reject
- Decision agreement: 72.1%
- Cohen's kappa: 0.327

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.403 (p=1.94e-106)
- Spearman rho (AI mean rate vs human mean): 0.420 (p=1.02e-116)
- Pearson r (AI mean rate vs human mean): 0.411 (p=3.04e-111)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.971 | 3.40 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.749 | 3.93 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.410 | 4.52 | 6.94 |
