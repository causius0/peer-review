# Claude Peer-Review Benchmark Report

**Model:** openrouter/dots-studio/dots-3-note-preview:free  •  **Papers:** 2713  •  **Run (UTC):** 2026-09-15 18:40:14.351245+00:00

## Agreement with human accept/reject
- Decision agreement: 58.3%
- Cohen's kappa: 0.253

## Correlation with human ratings
- Spearman rho (accept prob vs human mean): 0.450 (p=1.34e-135)
- Spearman rho (AI mean rate vs human mean): 0.436 (p=2.35e-126)
- Pearson r (AI mean rate vs human mean): 0.457 (p=7.49e-140)

## Human ceiling (inter-reviewer)
- Fleiss' kappa (4 reviewers): 0.295
- Unanimous papers: 36.9%
- Mean reviewer-score std: 1.04

## Accuracy by difficulty tier
| tier | n | decision accuracy | AI mean rate | human mean rate |
|---|---|---|---|---|
| 1 easy reject (bottom 20%) | 544 | 0.608 | 5.19 | 3.62 |
| 2 hard (middle 60%) | 1595 | 0.476 | 6.33 | 5.41 |
| 3 easy accept (top 20%) | 574 | 0.859 | 6.77 | 6.95 |
