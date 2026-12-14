---
title: Preconditioned Flow Matching Reproduction
emoji: 🧪
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
pinned: false
---

# Preconditioned Flow Matching: Table 1 reproduction

**Release status: draft.** This directory is the submission Space's staging root; it is not yet a submission. The [paper's Table 1](https://arxiv.org/html/2603.02337v5#S5.T1) compares an enlarged unpreconditioned baseline and learned NF/FM preconditioners at 3.37M total parameters on class-conditional latent MNIST. The reported parameters do not establish equal latency.

## Required contents before the approved release

| Item | Target |
| --- | --- |
| Runnable experiment and exact dependency versions | `reproduction/` |
| Commands, dataset and metrics settings | `reproduction/README.md` and the run manifests |
| Published reference and independent decoded-image measurements | [results.json](results.json), [verified report](reproduction/evidence/table1/REPORT.md) |
| Successful and failed logs, scrubbed of sensitive data | `reproduction/runs/` and `reproduction/engineering/` |
| Evidence-backed verdict with caveats | `evidence.json` |
| Scrubbed agent trace in a Hub dataset | Hub dataset link in `evidence.json` |
| Build entry | Explainer Space link in `evidence.json` |

Copy only approved files into the staging tree before publication. Do not copy private repository metadata, tokens, absolute home paths, unreviewed logs, sample fixtures, or blank files presented as run evidence. The dashboard does not train a model or submit the form.

## Candidate setup and interpretation

Use the [documented single invocation per seed](reproduction/README.md) with the [exact frozen caps and CLI](reproduction/docs/CANDIDATE.md). The executed code revision is `88d2d94388ff1383b2e89e9587cd046dc3732f76`. Both independent seeds completed; the verdict is **inconclusive**. Paper protocol metrics are reference values, not reproduced numbers. This app never launches compute.

**Evidence review is not metric recomputation.** The Space includes a redacted audit copy and the frozen outputs; it is not a pair of native run exports. The [reproduction instructions](reproduction/README.md#review-the-evidence-or-regenerate-the-historical-report) distinguish the public review path from private offline reaggregation.
