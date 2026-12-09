# Preconditioned Flow Matching: MNIST Table 1 reproduction

Private working package for the NeurIPS 2026 ML Intern Reproductions challenge. The published result is a reference, not our result. The reduced CPU plumbing check is not the authorized Colab Pro pilot or full reproduction.

## Experiment

A class-conditional, latent MNIST generator is trained directly or after a learned invertible transform. Each variant shares the 64-dimensional VAE. The active parameter counts used by the three core configurations are 3,372,427 (reconstructed unpreconditioned control), 3,374,401 (NF total), and 3,372,390 (FM total). The paper reports each rounded to 3.37M. The released default unpreconditioned recipe is smaller; the exact author architecture of the enlarged control is not specified.

The challenge card's pinned revision, `12b8d7722c01a709447cbc11d893e218b1f31793`, contains only website assets. Runnable author source is pinned to `3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6`. The [protocol](docs/PROTOCOL.md) documents the significance of the pin, recipe deviations, decision rules and separation of reference from experimental values.

## Quick start

Use Python 3.12 and Git. A fresh local virtual environment is recommended. For an NVIDIA runtime, ensure a supported driver, then run:

```bash
bash env/setup.sh && python scripts/run_experiment.py --profile smoke --device auto --provider local --output runs/local-smoke
```

For an explicit CPU-only local test, prefix the setup command with `PFM_CPU_WHEELS=1` and pass `--device cpu`. Each smoke variant trains at a much smaller scale and generates 20 samples by default. This is a wiring check. The Colab notebook can be generated with the included builder. The staged diagnostic runs used CPU and Modal L4. The full profile consumes far more resources; never start it on paid infrastructure without an approved budget and stop condition. See the [submission checklist](docs/SUBMISSION.md) and [explainer staging](spaces/explainer/).

Each run directory contains the resolved configs, per-stage logs, dependency list, manifest, decoded samples, metric JSON, and timing files. Keep any checkpoints private until separately reviewed. Independent metrics aren't presumed identical to the authors' undisclosed definitions. The full run stores original decoded outputs and records any metric subsampling explicitly.

## Present evidence

- The local reduced CPU run exercised training, sampling/inversion, VAE decoding, and the dependency-light independent metric path for the three core variants.
- Colab GPU runtime and its budget have not yet been verified. This snapshot predates any scientific assessment. See the companion results file for the separately labeled Modal diagnostic.
- No numerical reproduction verdict has been reached. Small-sample metrics and CPU smoke latencies are not Table 1 evidence or reliable GPU estimates.
