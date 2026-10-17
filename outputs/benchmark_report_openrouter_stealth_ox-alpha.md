# Claude Peer-Review Benchmark Report

**Model:** openrouter/stealth/ox-alpha  •  **Papers:** 5  •  **Run (UTC):** 2026-08-30 18:34:52.186125+00:00

## Agreement with human accept/reject
- Decision agreement: 80.0%
- Cohen's kappa: 0.615

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.821 (p=0.0886)
- Spearman rho (AI mean rate vs human mean): 0.816 (p=0.0922)
- Pearson r (AI mean rate vs human mean): 0.823 (p=0.0867)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 1 | 1.000 | 4.00 | 4.25 |
| 2 hard (middle 60%) | 3 | 0.667 | 5.42 | 5.42 |
| 3 easy accept (top 20%) | 1 | 1.000 | 6.50 | 6.00 |
