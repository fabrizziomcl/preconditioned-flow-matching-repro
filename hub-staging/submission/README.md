---
title: Preconditioned Flow Matching Reproduction
emoji: 🧪
colorFrom: indigo
colorTo: teal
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
| Reference numbers and actual paper-protocol versus independent results | `evidence.json`, `reproduction/runs/` |
| Successful and failed logs, scrubbed of sensitive data | `reproduction/runs/` |
| Evidence-backed verdict with caveats | `evidence.json` |
| Scrubbed agent trace in a Hub dataset | Hub dataset link in `evidence.json` |
| Build entry | Explainer Space link in `evidence.json` |

Copy only approved files into the staging tree before publication. Do not copy private repository metadata, tokens, absolute home paths, unreviewed logs, sample fixtures, or blank files presented as run evidence. The dashboard does not train a model or submit the form.

## Personal note

<!-- Written by the participant before publication. -->

## Candidate setup

See the [explicit frozen caps and CLI](reproduction/docs/CANDIDATE.md). The science runner is pinned to f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5. A separately authorized runtime is required for data collection; this app does not launch anything. No candidate result is staged.
