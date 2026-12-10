# Bounded Table 1 reproduction

This benchmark runs the 3.37M enlarged, NF and FM variants, independent decoded-image metrics, and a timing-only equal-NFE sweep. Run once per training seed, sequentially, only after authorizing GPU spend and provisioning the private Modal environment and artifact volume. Use a unique run ID. The staging machine's tested CLI version was `modal==1.5.0`. Authenticate with your own Modal workspace, replace `main` if needed, and provision a private `pfm-table1-artifacts` volume there. The CLI version is separate from the worker's pinned Python dependencies. For a fresh reproduction, do not use the original seed-0 recovery flag.

    modal run --env main scripts/modal_job.py::candidate --run-id YOUR-UNIQUE-ID --seed 0 --authorized

Repeat with --seed 1 after seed 0 stops. Download the durable evidence roots and aggregate offline:

    python scripts/aggregate_candidate_results.py --candidate PATH_TO_SEED0 --candidate PATH_TO_SEED1 --output-dir REPORT_DIR

See the [frozen protocol](hub-staging/submission/reproduction/docs/CANDIDATE.md), [verified results](evidence/table1/REPORT.md) and env/requirements.txt. Executed launch/runner source: 88d2d94388ff1383b2e89e9587cd046dc3732f76. Authors' source: 3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6. Nothing launches paid compute from the Space UI.

## Evidence boundary
The two scientific seeds use a bounded protocol, not full Table 1 parity. Durable logs are archived per run; provider control-plane events were not retained for the earlier cancellation. Native arrays and checkpoints remain private; manifests retain provenance and hashes. The verdict is inconclusive.

## Project materials

- [Full replication report](docs/FULL_REPLICATION_REPORT.md), [experiment ledger](docs/EXPERIMENT_LEDGER.md), [Research One-Pager](docs/RESEARCH_ONE_PAGER.md), and [technical blog draft](docs/TECHNICAL_BLOG_DRAFT.md).
- [Private Hugging Face staging trees](hub-staging/README.md) and [submission checklist](docs/SUBMISSION.md).
- [Frozen launcher and CLI settings](hub-staging/submission/reproduction/docs/CANDIDATE.md), [locked top-level GPU dependencies](env/requirements.txt), and [pinned upstream setup](env/setup.sh).
