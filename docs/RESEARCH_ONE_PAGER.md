# Research one-pager | Latent preconditioning on MNIST

## Question and why it matters
At about 3.37M parameters, does spending capacity on a learned change of coordinates improve generated digits compared with spending it all on a larger flow-matching generator? Does the extra inverse stage pay for itself?

## Key findings
In our two-seed, reduced Table 1 study, NF improved precision and MMD² and reduced batch-128 latency by ~39% in both seeds, but lowered recall; FID improved by 0.15 in one seed and worsened by 0.03 in the other. FM improved precision slightly but worsened FID, MMD² and recall in both. Verdict: **inconclusive** under the frozen all-metric rule. Total gross Modal usage was US$22.41, including pilots and the cancelled attempt.

## Possible uses
Use NF as a quality/coverage/latency trade-off, not as a blanket upgrade. The package separates inverse time from the main solver and VAE decode, so a reader can decide which cost matters for their application.

## Open questions
Would the same result hold at full training scale or with a truly held-out test split? What features, kernel and exact protocol produced Table 1? The timing-only equal-NFE sweep does not measure quality at comparable latency.

## Dated sources
Checked 2026-12-10 UTC: [paper v5, Table 1](https://arxiv.org/html/2603.02337v5#S5.T1), [pinned authors' release](https://github.com/ahxmeds/preconditioned-flow-matching/tree/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6), [two-seed results and rerun evidence](../evidence/table1/README.md), [protocol](CANDIDATE.md).
