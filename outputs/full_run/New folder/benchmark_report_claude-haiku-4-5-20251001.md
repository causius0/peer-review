# Claude Peer-Review Benchmark Report

**Model:** claude-haiku-4-5-20251001  •  **Papers:** 2500  •  **Run (UTC):** 2026-08-31 20:24:39.213657+00:00

## Agreement with human accept/reject
- Decision agreement: 62.2%
- Cohen's kappa: 0.328

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.597 (p=1.25e-241)
- Spearman rho (AI mean rate vs human mean): 0.597 (p=6.04e-241)
- Pearson r (AI mean rate vs human mean): 0.605 (p=4.55e-249)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 500 | 0.608 | 5.30 | 3.61 |
| 2 hard (middle 60%) | 1470 | 0.508 | 6.45 | 5.41 |
| 3 easy accept (top 20%) | 530 | 0.949 | 7.34 | 6.93 |
