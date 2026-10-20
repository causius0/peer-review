# Post-hoc Rescore (no new API calls)

Primary target: human reviewer-score majority (3+ of 4 reviewers at rating >= 6); 2-2 ties count as reject. This is the same quantity as the Fleiss' kappa ceiling. Meta-decision kappa (the runners' original target) is reported separately. CIs are 95% percentile bootstrap over papers (1000 resamples, seed 42).

## full: each model on its own full run


| model | n | human Fleiss' κ (same set) | κ vs score-majority [95% CI] | agree | κ vs meta-decision | ρ rating [95% CI] | leniency (AI−human) | AI accept% | human accept% | meta accept% |
|---|---|---|---|---|---|---|---|---|---|---|
| openrouter_stealth_ox-alpha | 403 | 0.314 | 0.485 [0.395, 0.573] | 0.749 | 0.645 | 0.630 [0.564, 0.688] | -0.01 | 41.2% | 42.4% | 40.0% |
| claude-haiku-4-5-20251001 | 2500 | 0.297 | 0.282 [0.257, 0.308] | 0.598 | 0.328 | 0.597 [0.570, 0.622] | +1.04 | 75.0% | 38.0% | 37.3% |
| openrouter_minimax_minimax-m2.7:free | 2715 | 0.295 | 0.262 [0.233, 0.291] | 0.608 | 0.298 | 0.447 [0.416, 0.481] | +0.57 | 62.9% | 38.1% | 37.2% |
| openrouter_dots-studio_dots-3-note-preview:free | 2713 | 0.294 | 0.227 [0.200, 0.256] | 0.577 | 0.268 | 0.436 [0.404, 0.471] | +0.82 | 69.6% | 38.0% | 37.1% |
| openrouter_nvidia_nemotron-3-super-120b-a12b:free | 2715 | 0.295 | 0.212 [0.183, 0.243] | 0.574 | 0.244 | 0.396 [0.363, 0.430] | +0.56 | 67.1% | 38.1% | 37.2% |
| openrouter_minimax_minimax-m3:free | 2715 | 0.295 | 0.172 [0.141, 0.202] | 0.665 | 0.224 | 0.420 [0.389, 0.451] | -1.43 | 10.0% | 38.1% | 37.2% |
| openrouter_glm-4.7-flash | 2715 | 0.295 | 0.157 [0.131, 0.184] | 0.527 | 0.178 | 0.396 [0.361, 0.427] | +0.93 | 75.8% | 38.1% | 37.2% |
| openrouter_liquid_lfm-2.5-2.6b:free | 2715 | 0.295 | 0.058 [0.037, 0.081] | 0.450 | 0.074 | 0.217 [0.180, 0.254] | +1.70 | 85.4% | 38.1% | 37.2% |

## common: all models on the shared paper set (controlled comparison)


| model | n | human Fleiss' κ (same set) | κ vs score-majority [95% CI] | agree | κ vs meta-decision | ρ rating [95% CI] | leniency (AI−human) | AI accept% | human accept% | meta accept% |
|---|---|---|---|---|---|---|---|---|---|---|
| openrouter_stealth_ox-alpha | 403 | 0.314 | 0.485 [0.395, 0.573] | 0.749 | 0.645 | 0.630 [0.564, 0.688] | -0.01 | 41.2% | 42.4% | 40.0% |
| claude-haiku-4-5-20251001 | 403 | 0.314 | 0.319 [0.252, 0.387] | 0.633 | 0.335 | 0.596 [0.528, 0.656] | +1.05 | 76.2% | 42.4% | 40.0% |
| openrouter_minimax_minimax-m2.7:free | 403 | 0.314 | 0.263 [0.180, 0.345] | 0.615 | 0.273 | 0.433 [0.346, 0.516] | +0.60 | 64.5% | 42.4% | 40.0% |
| openrouter_dots-studio_dots-3-note-preview:free | 403 | 0.314 | 0.217 [0.145, 0.298] | 0.581 | 0.224 | 0.431 [0.345, 0.517] | +0.89 | 73.4% | 42.4% | 40.0% |
| openrouter_nvidia_nemotron-3-super-120b-a12b:free | 403 | 0.314 | 0.200 [0.120, 0.277] | 0.578 | 0.195 | 0.328 [0.233, 0.410] | +0.55 | 68.2% | 42.4% | 40.0% |
| openrouter_minimax_minimax-m3:free | 403 | 0.314 | 0.142 [0.072, 0.217] | 0.623 | 0.196 | 0.415 [0.326, 0.494] | -1.41 | 10.2% | 42.4% | 40.0% |
| openrouter_glm-4.7-flash | 403 | 0.314 | 0.134 [0.058, 0.203] | 0.533 | 0.172 | 0.397 [0.316, 0.485] | +0.96 | 75.7% | 42.4% | 40.0% |
| openrouter_liquid_lfm-2.5-2.6b:free | 403 | 0.314 | 0.041 [-0.016, 0.098] | 0.467 | 0.072 | 0.189 [0.092, 0.276] | +1.67 | 87.3% | 42.4% | 40.0% |
