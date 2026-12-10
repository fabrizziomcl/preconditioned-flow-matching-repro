# Bounded Table 1 reproduction

This benchmark runs the 3.37M enlarged, NF and FM variants, independent decoded-image metrics, and a timing-only equal-NFE sweep. Run once per training seed, sequentially, only after authorizing GPU spend and provisioning the private Modal environment and artifact volume. Use a unique run ID. For a fresh reproduction, do not use the original seed-0 recovery flag.

    modal run --env main scripts/modal_job.py::candidate --run-id YOUR-UNIQUE-ID --seed 0 --authorized

Repeat with --seed 1 after seed 0 stops. Download the durable evidence roots and aggregate offline:

    python scripts/aggregate_candidate_results.py --candidate PATH_TO_SEED0 --candidate PATH_TO_SEED1 --output-dir REPORT_DIR

See the [frozen protocol](docs/CANDIDATE.md), [verified results](evidence/table1/REPORT.md) and env/requirements.txt. Executed launch/runner source: 88d2d94388ff1383b2e89e9587cd046dc3732f76. Authors' source: 3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6. Nothing launches paid compute from the Space UI.

## Evidence boundary
The two scientific seeds use a bounded protocol, not full Table 1 parity. Durable logs are archived per run; provider control-plane events were not retained for the earlier cancellation. Native arrays and checkpoints remain private; manifests retain provenance and hashes. The verdict is inconclusive.

## Earlier engineering notes

# Preconditioned Flow Matching · MNIST Table 1 reproduction

This is the private integration branch for the NeurIPS 2026 ML Intern Reproductions entry. It combines the pinned runner, analysis and tests, technical report, and reviewed Hugging Face staging tree. It is **not** a public release, a submission, or a claim of reproduction. Candidate results are not present in this snapshot; smoke and calibration runs are diagnostic only.

## Start here

| Need | Path |
|---|---|
| Full scientific protocol, published Table 1, calibration, limitations and verdict gates | [Replication report](docs/FULL_REPLICATION_REPORT.md) |
| Run inventory, failed attempts, and candidate result placeholders | [Experiment ledger](docs/EXPERIMENT_LEDGER.md) |
| Exact bounded experiment and launcher interface | [Frozen two-seed protocol](hub-staging/submission/reproduction/docs/CANDIDATE.md), [candidate launcher](scripts/modal_job.py) |
| Pinned local or provider environment and entry point | [Environment](env/requirements.txt), [setup](env/setup.sh), [profiles](configs/profiles.yaml), [runner](scripts/run_experiment.py), [Colab smoke notebook](notebooks/colab_smoke.ipynb) |
| Independent image metrics, inference timing and paired aggregation | [Evaluator](scripts/evaluate.py), [timing](scripts/time_sampling.py), [aggregator](scripts/aggregate_candidate_results.py), [synthetic aggregator tests](tests/test_aggregate_candidate_results.py) |
| Private staging for reproduction and interactive Explainer Spaces | [Hub staging index](hub-staging/README.md), [reproduction Space](hub-staging/submission/README.md), [Explainer](hub-staging/explainer/README.md) |
| Reviewed engineering evidence, trace card draft, approval gates | [Reviewed logs](hub-staging/submission/reproduction/engineering/README.md), [trace card](hub-staging/trace_dataset/README.md), [readiness](hub-staging/STAGING.md), [submission checklist](docs/SUBMISSION.md) |

## Frozen scope

- [Official claim card](https://neurips-2026-mlintern-repro-papers.static.hf.space/index.html#2603.02337) and [paper v5](https://arxiv.org/abs/2603.02337v5), Table 1. The card's author-code revision `12b8d7722c01a709447cbc11d893e218b1f31793` contains only project-site assets. Runnable upstream is pinned at [`3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6`](https://github.com/ahxmeds/preconditioned-flow-matching/tree/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6).
- Candidate launcher pinned at [`f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5`](https://github.com/fabrizziomcl/preconditioned-flow-matching-repro/commit/f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5). Compare enlarged unpreconditioned (3,372,427 active parameters), NF (3,374,401), and FM (3,372,390), sharing one VAE within each training seed. The exact author-enlarged architecture is not known.
- Bounded Modal design: one NVIDIA L4 per invocation, distinct training seeds 0 and 1, sample/reference seed 42, 100 VAE epochs, 250 main epochs for each method, NF 15,000 preconditioner steps, FM 250 preconditioner epochs. The primary point generates and independently scores 3,000 balanced digits per method per seed, 60 main ODE evaluations each plus 60 inverse ODE evaluations for FM. NF has a timed direct inverse; zero inverse ODE evaluations does not mean zero compute. The 130-output timing-only sweep is not quality evidence.
- The upstream training split includes official MNIST test data in its latent flows; our independent test reference is therefore not held out from the generator. The paper does not fully specify the metric protocol. Treat directional comparisons separately from exact numerical reproduction.

## Run the local plumbing check

```bash
bash env/setup.sh && python scripts/run_experiment.py --profile smoke --device auto --provider local --output runs/local-smoke
```

For a CPU-only installation, use `PFM_CPU_WHEELS=1 bash env/setup.sh` and `--device cpu`. The smoke pass is a reduced software test, not a reproduction. For scientific work use only the separately authorized bounded launcher, not the heavy legacy `full --budget all` defaults. No Space UI launches compute.

When both complete native per-seed evidence exports are available privately:

```bash
python scripts/aggregate_candidate_results.py \
  --candidate /path/to/seed-0-export --candidate /path/to/seed-1-export \
  --output-dir reports/candidate
```

This validates provenance and writes `results.json` and `REPORT.md`. Without both validated seeds it does not assert paired conclusions. A preliminary report needs the explicit preliminary flag and should not be promoted to a final verdict.

## Current status

- **Latest engineering check:** the separate full-shape Modal preflight completed in 742.537 s at a provider-posted gross USD 0.22006930. It checked all three CUDA arms and the frozen Inception path at 100 generated/reference images per arm. It is not a candidate result. See the [preflight report](docs/FULL_REPLICATION_REPORT.md#full-shape-cuda-preflight-engineering-only).
- **Candidate:** Seed 0 (`pfm-candidate-20261209-s0`) was dispatched once at pinned `f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5` as [Modal `ap-V68p3kA9wiuMtW6TfOwnjd`](https://modal.com/apps/fabrizziomcl/main/ap-V68p3kA9wiuMtW6TfOwnjd). The verified state is **provisioning, pending VAE**: no stage or scientific result is asserted. The approved ceiling is 16 h, one L4, hard 4 physical CPU cores and 16 GiB memory, no retries. Seed 1 has not started; it requires seed 0 completion, budget clearance, and zero live tasks.

## Release is not ready

The staging tree contains reviewed/redacted engineering logs and Space drafts. It contains no private raw logs or agent transcript, no candidate measurements, and no published trace dataset. The draft result is inconclusive pending review of completed candidate evidence; do not fill gaps with literature or smoke numbers. Validate scientific artifacts, full sanitized successful and failed logs, public trace, both Spaces, and form access before publication or submission. The user writes the personal takeaway and the Explainer's personal README section. Publication and submission each require authorization.
