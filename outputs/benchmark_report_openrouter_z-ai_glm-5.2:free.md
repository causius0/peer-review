# Claude Peer-Review Benchmark Report

**Model:** openrouter/z-ai/glm-5.2:free  •  **Papers:** 4  •  **Run (UTC):** 2026-09-05 18:25:12.989532+00:00

## Agreement with human accept/reject
- Decision agreement: 50.0%
- Cohen's kappa: -0.333

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): -0.600 (p=0.4)
- Spearman rho (AI mean rate vs human mean): -0.316 (p=0.684)
- Pearson r (AI mean rate vs human mean): -0.208 (p=0.792)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 1 | 1.000 | 4.50 | 4.00 |
| 2 hard (middle 60%) | 2 | 0.500 | 4.75 | 5.00 |
| 3 easy accept (top 20%) | 1 | 0.000 | 4.50 | 7.00 |
