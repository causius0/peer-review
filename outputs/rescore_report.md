# Rescore: train split (no new API calls)

Paper set: 2715 papers, identical for every model below. Runs that did not review all 2715 papers are excluded (listed at the end). CIs are 95% percentile bootstrap over papers (1000 resamples, seed 42); differences vs. the human use paired resamples.

## Main comparison: model vs. a single human reviewer (leave-one-out)

Target for each held-out reviewer i: the other three reviewers (decision: >= 2 of 3 rate >= 6; rating: their mean). Both the held-out human and the model are scored against it; scores are averaged over the four hold-outs.

| reviewer | κ LOO [95% CI] | Δκ vs human [95% CI] | ρ LOO [95% CI] | Δρ vs human [95% CI] | leniency | accept % |
|---|---|---|---|---|---|---|
| **human (single reviewer)** | 0.352 [0.324, 0.379] | — | 0.453 [0.427, 0.478] | — | 0.00 | 49.9% |
| MiniMax-M2.7 | 0.287 [0.257, 0.317] | -0.065 [-0.103, -0.027] | 0.426 [0.395, 0.455] | -0.028 [-0.060, +0.006] | +0.57 | 62.9% |
| MiniMax-M3 | 0.134 [0.114, 0.154] | -0.218 [-0.250, -0.186] | 0.399 [0.367, 0.430] | -0.054 [-0.088, -0.019] | -1.43 | 10.0% |
| Nemotron-3 Super 120B | 0.247 [0.217, 0.277] | -0.106 [-0.142, -0.067] | 0.376 [0.346, 0.408] | -0.077 [-0.110, -0.040] | +0.56 | 67.1% |
| GLM-4.7-Flash | 0.193 [0.163, 0.221] | -0.160 [-0.198, -0.120] | 0.376 [0.345, 0.406] | -0.077 [-0.112, -0.042] | +0.93 | 75.8% |
| LFM-2.5 2.6B | 0.076 [0.052, 0.099] | -0.277 [-0.310, -0.240] | 0.207 [0.173, 0.241] | -0.247 [-0.287, -0.206] | +1.70 | 85.4% |

## Secondary metrics

Human Fleiss' κ among the 4 reviewers on this set: 0.295. Accept rates: single reviewer 49.9%, 4-reviewer majority 38.1%, ICLR meta-decision 37.2%.

| model | κ vs 4-reviewer majority [95% CI] | agree | κ vs meta-decision [95% CI] | ρ vs 4-reviewer mean [95% CI] | leniency [95% CI] |
|---|---|---|---|---|---|
| MiniMax-M2.7 | 0.262 [0.231, 0.293] | 0.608 | 0.298 [0.267, 0.327] | 0.447 [0.416, 0.479] | +0.57 [+0.54, +0.62] |
| MiniMax-M3 | 0.172 [0.143, 0.201] | 0.665 | 0.224 [0.194, 0.255] | 0.420 [0.387, 0.453] | -1.43 [-1.47, -1.38] |
| Nemotron-3 Super 120B | 0.212 [0.182, 0.243] | 0.574 | 0.244 [0.212, 0.272] | 0.396 [0.364, 0.429] | +0.56 [+0.50, +0.63] |
| GLM-4.7-Flash | 0.157 [0.130, 0.185] | 0.527 | 0.178 [0.152, 0.204] | 0.396 [0.363, 0.427] | +0.93 [+0.88, +0.98] |
| LFM-2.5 2.6B | 0.058 [0.037, 0.081] | 0.450 | 0.074 [0.054, 0.095] | 0.217 [0.181, 0.252] | +1.70 [+1.59, +1.82] |

## Excluded (incomplete) runs

- Claude Haiku 4.5 (`claude-haiku-4-5-20251001`): 2500 of 2715 papers
- dots-3 (preview) (`openrouter_dots-studio_dots-3-note-preview:free`): 2713 of 2715 papers
- ox-alpha (`openrouter_stealth_ox-alpha`): 403 of 2715 papers
- GLM-5.2 (`openrouter_z-ai_glm-5.2:free`): 4 of 2715 papers
