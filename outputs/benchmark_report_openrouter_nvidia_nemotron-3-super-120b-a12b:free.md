# Claude Peer-Review Benchmark Report

**Model:** openrouter/nvidia/nemotron-3-super-120b-a12b:free  •  **Papers:** 2715  •  **Run (UTC):** 2026-09-13 02:20:56.521239+00:00

## Agreement with human accept/reject
- Decision agreement: 56.1%
- Cohen's kappa: 0.216

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.376 (p=3.98e-92)
- Spearman rho (AI mean rate vs human mean): 0.396 (p=1.64e-102)
- Pearson r (AI mean rate vs human mean): 0.323 (p=9.03e-67)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.557 | 5.06 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.455 | 6.07 | 5.41 |
| 3 easy accept (top 20%) | 576 | 0.856 | 6.39 | 6.94 |
