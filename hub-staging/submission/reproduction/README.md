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
