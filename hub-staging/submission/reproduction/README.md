# Bounded Table 1 reproduction

This benchmark runs the 3.37M enlarged, NF and FM variants, independent decoded-image metrics, and a timing-only equal-NFE sweep. Run once per training seed, sequentially, only after authorizing GPU spend and provisioning the private Modal environment and artifact volume. Use a unique run ID. For a fresh reproduction, do not use the original seed-0 recovery flag.

    modal run --env main scripts/modal_job.py::candidate --run-id YOUR-UNIQUE-ID --seed 0 --authorized

Repeat with --seed 1 after seed 0 stops. Download the durable evidence roots and aggregate offline:

    python scripts/aggregate_candidate_results.py --candidate PATH_TO_SEED0 --candidate PATH_TO_SEED1 --output-dir REPORT_DIR

See the [frozen protocol](docs/CANDIDATE.md), [verified results](evidence/table1/REPORT.md) and env/requirements.txt. Executed launch/runner source: 88d2d94388ff1383b2e89e9587cd046dc3732f76. Authors' source: 3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6. Nothing launches paid compute from the Space UI.

## Evidence boundary
The two scientific seeds use a bounded protocol, not full Table 1 parity. Durable logs are archived per run; provider control-plane events were not retained for the earlier cancellation. Native arrays and checkpoints remain private; manifests retain provenance and hashes. The verdict is inconclusive.

## Earlier engineering notes

# Preconditioned Flow Matching: bounded independent comparison

Review snapshot for arXiv:2603.02337v5, Table 1, latent MNIST. The science runner, configuration and environment are mirrored from candidate revision f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5, with author source pinned to 3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6. Neither the Gradio nor Static Space offers a launch action or credentials. The account-bound paid compute launcher is not shipped. The local CLI calls no remote job service; setup downloads published dependencies and pinned author code.

## Start safely

From this directory, check the entry point with `python scripts/run_experiment.py --help`. With Git, Python 3.12, a private local virtual environment and CPU resources, verify plumbing:

~~~bash
PFM_CPU_WHEELS=1 bash env/setup.sh && python scripts/run_experiment.py --profile smoke --device cpu --provider local --output runs/new-cpu-smoke
~~~

This is a diagnostic, not the candidate comparison. See the [frozen settings and exact CLI](docs/CANDIDATE.md), [machine-readable plan](candidate-plan.json), [scientific protocol](docs/PROTOCOL.md), [release scope](docs/SUBMISSION.md), and [reviewed logs](engineering/README.md). The explicit overrides are essential; the generic candidate defaults in `configs/profiles.yaml` are smaller.

## Staged evidence

Paper reference values, CPU diagnostic, Modal L4 diagnostic and timing-only R3 calibration remain separate. No bounded comparison result or research-scale verdict is claimed. Preliminary verdict: inconclusive.
