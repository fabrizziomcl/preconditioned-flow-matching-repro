# PFM candidate reproduction report

Status: `complete_candidate`

Interpretation: `inconclusive`. Submission category: **inconclusive**.

## Attempts and engineering checks

- Attempt 1; seed 0: complete
- Attempt 2; seed 1: complete

## Seed 0 (complete_candidate)

G.7-inspired anchor, independently scored 3,000/3,000. End-to-end latency is the median for batch 128.

| Arm | FID | MMD² | Precision | Recall | ODE NFE | End-to-end ms |
|---|---:|---:|---:|---:|---:|---:|
| matched | 16.0365 | 0.0113834 | 0.729 | 0.343 | 60 | 246.748 |
| nf | 15.8836 | 0.0105478 | 0.835667 | 0.294667 | 60 | 149.598 |
| fm | 20.4325 | 0.0144234 | 0.758667 | 0.210667 | 120 | 250.178 |

Matched total ODE NFE sweep **timing only**, batch 128, no generated-quality metrics.

| ODE NFE | Matched ms | NF ms | FM ms |
|---:|---:|---:|---:|
| 60 | 242.733 | 149.407 | 140.848 |
| 120 | 466.473 | 270.034 | 249.847 |
| 240 | 910.639 | 509.043 | 475.463 |

Training stage wall seconds (shared VAE counted once). The JSON preserves non-additive timings:

| Stage | Seconds |
|---|---:|
| vae | 5089.581 |
| matched-flow | 5645.183 |
| nf-pre | 12107.904 |
| nf-flow | 4376.434 |
| fm-pre | 4274.003 |
| fm-flow | 1422.428 |

Seed 0 resumed from the verified checkpoint after 46 completed VAE epochs. The earlier cancelled VAE stage took 4434.955 s; combined VAE stage wall time was 9524.536 s, including replay. These are not inference timings. Modal posted US$1.329216 gross for the entire original cancelled attempt; that amount is not a phase-only charge or an out-of-pocket charge.
The checkpoint records the training state; bitwise equivalence across GPU containers was not established.

## Seed 1 (complete_candidate)

G.7-inspired anchor, independently scored 3,000/3,000. End-to-end latency is the median for batch 128.

| Arm | FID | MMD² | Precision | Recall | ODE NFE | End-to-end ms |
|---|---:|---:|---:|---:|---:|---:|
| matched | 15.3425 | 0.0108601 | 0.744 | 0.349667 | 60 | 240.649 |
| nf | 15.3745 | 0.00918489 | 0.852333 | 0.249 | 60 | 146.767 |
| fm | 25.6432 | 0.0201571 | 0.760667 | 0.224667 | 120 | 245.896 |

Matched total ODE NFE sweep **timing only**, batch 128, no generated-quality metrics.

| ODE NFE | Matched ms | NF ms | FM ms |
|---:|---:|---:|---:|
| 60 | 240.576 | 147.028 | 139.188 |
| 120 | 460.504 | 261.763 | 245.763 |
| 240 | 889.199 | 498.112 | 463.326 |

Training stage wall seconds (shared VAE counted once). The JSON preserves non-additive timings:

| Stage | Seconds |
|---|---:|
| vae | 9350.945 |
| matched-flow | 5579.291 |
| nf-pre | 11948.735 |
| nf-flow | 4348.285 |
| fm-pre | 4217.061 |
| fm-flow | 1402.034 |

## Paired deltas (learned minus enlarged baseline)

Observed range is not a confidence interval; n=2.

| Arm | Metric | Seed 0 | Seed 1 | Mean | Observed range |
|---|---|---:|---:|---:|---:|
| nf | fid | -0.152917 | 0.0319931 | -0.0604617 | [-0.152917, 0.0319931] |
| nf | mmd_squared | -0.000835559 | -0.00167519 | -0.00125537 | [-0.00167519, -0.000835559] |
| nf | precision | 0.106667 | 0.108333 | 0.1075 | [0.106667, 0.108333] |
| nf | recall | -0.0483333 | -0.100667 | -0.0745 | [-0.100667, -0.0483333] |
| fm | fid | 4.39596 | 10.3007 | 7.34834 | [4.39596, 10.3007] |
| fm | mmd_squared | 0.00304003 | 0.00929704 | 0.00616853 | [0.00304003, 0.00929704] |
| fm | precision | 0.0296667 | 0.0166667 | 0.0231667 | [0.0166667, 0.0296667] |
| fm | recall | -0.132333 | -0.125 | -0.128667 | [-0.132333, -0.125] |

## Limits

- Directional support only when both learned variants improve every measured metric against the matched baseline in both complete training seeds. Ties or mixed signs are inconclusive. No inference of statistical significance, equivalence, or falsification.
- Two seeds are descriptive only: individual paired deltas, their mean and observed range; no powered interval.
- Candidate training caps and reconstructed enlarged baseline are not exact paper protocol.
- Official test reference overlaps latent training. Independent Inception metrics use a fixed 3,000/3,000 per seed and do not authenticate the paper's metric definitions.
- Appendix G.7-inspired 60/60 anchor is not authenticated Table 1 sampler settings.
- Matched-NFE sweep is timing-only, not quality at matched latency, and NF has one extra direct inverse outside ODE NFE.
- Missing image/checkpoint payloads leave hash-link checks, not standalone recomputation.
