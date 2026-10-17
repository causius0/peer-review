# Claude Peer-Review Benchmark Report

**Model:** claude-haiku-4-5-20251001  •  **Papers:** 8  •  **Run (UTC):** 2026-08-22 13:40:47.328001+00:00

## Agreement with human accept/reject
- Decision agreement: 37.5%
- Cohen's kappa: 0.000

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): -0.197 (p=0.639)
- Spearman rho (AI mean rate vs human mean): 0.053 (p=0.901)
- Pearson r (AI mean rate vs human mean): -0.119 (p=0.78)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 3 | 0.000 | 6.67 | 5.08 |
| 2 hard (middle 60%) | 1 | 1.000 | 6.25 | 5.75 |
| 3 easy accept (top 20%) | 4 | 0.500 | 6.69 | 6.12 |
