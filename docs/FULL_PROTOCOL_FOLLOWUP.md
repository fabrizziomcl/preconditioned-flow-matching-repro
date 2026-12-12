# PFM Table 1 follow-up: protocol and launch gates

**Status: planned; no new execution or spend.** Keep the existing two-seed bounded result frozen. It remains inconclusive. This follow-up is an independent replication, not a recovery of the original Table 1 run or its agent trace.

## Primary comparison

Compare the reconstructed enlarged control (3,372,427 active parameters), NF (3,374,401), and FM (3,372,390). Share one VAE checkpoint per seed across all three arms. Do not warm-start the full protocol from the bounded candidate: its shorter cosine horizon changes the optimization trajectory. Pin the paper, upstream code, environment, seeds, data and checkpoint selection before dispatch.

Use the disclosed main horizon (1,000 epochs), the disclosed NF horizon (450 epochs), and the disclosed FM-preconditioner horizon (650 epochs) as the primary protocol. Preserve the released VAE cap (1,000 epochs) as a declared assumption, since the paper does not pin its duration. Reconcile optimizer and batch settings against Appendix I before building a new profile. In particular, 450 NF epochs at 17 updates/epoch in the existing single-process adaptation are not the release's 75,000 updates. Treat the pinned author-release schedules as a separate sensitivity, not the same experiment. The exact enlarged architecture, Table 1 metric implementation and sampler are still not authenticated; do not claim exact numerical parity.

Report independently scored decoded-image FID, MMD², precision and recall with equal class balance and sample counts, separately from paper-protocol metrics if the latter become available. The release-style all-latents workflow overlaps the official test reference; label it explicitly. A leakage-free, train-only sensitivity uses a train-derived validation split and untouched official test; do not mix the two evaluations.

## Quality at fixed latency

1. Use one GPU type, identical inference batch (128), precision, warm-up, repetitions, timing boundaries and fixed noise/labels across arms. Measure main generation, transform inversion (including direct NF inverse), VAE decoding and synchronized end-to-end median.
2. Before scoring quality, select a latency target from overlapping operating points. Around 250 ms/batch is an initial bracket from the bounded run, not a guarantee for new checkpoints. Fix solver, batches and step allocation by timing only. Require each arm to land within ±5% of the chosen target or report the match as unavailable. Preserve total NFE and FM's split between main and inverse solves.
3. At locked points, score quality on the same frozen, balanced sample sets. Preselect a common sample count and report it, comparing like with like. Do not infer quality from the old timing-only sweep. Report seeds individually and specify which interpretations are directional or uncertain.

## Launch and trace

- Preflight CPU: compare parameter/config manifests; test per-phase fingerprints and tiny same-horizon checkpoint resume. The pinned upstream `runtime.py::fit` already serializes model, optimizer, scheduler, scaler, EMA, RNG and step-stream state and rejects a changed cosine duration. The bounded wrapper normally quarantines interrupted checkpoints; the original seed-0 VAE recovery is not a general resume path. Add a fresh-namespace resume guard and preserve both `last.pt` and any `best.pt`, since best-score restoration depends on the latter. A broken or missing receipt blocks downstream phases. Never reuse diagnostic checkpoints or prepared caches from another run.
- Modal: split long jobs with persistent checkpoint and optimizer/EMA state, enforce one writer per stage, place budget and timeout gates before dispatch, and verify checkpoint hashes after each handoff. Train the shared VAE first; independent arms may run in parallel only within an explicitly approved budget, same GPU type, and provider limits. Do not chain retries automatically.
- ML Intern: open a **new** session from the official paper claim, with Jobs/Sandboxes budget zero for the protocol step. Archive the authentic native single-session export as soon as the first turn finishes and after later milestones. Record only work that session actually performed. Modal-launched work, if any, needs its own execution receipts; do not describe an independent protocol review as the driver of training.

## Feasibility (estimate, not a launch authorization)

Stage scaling from the prior clean run and the L4 pilot puts the Appendix-style protocol at approximately **42–49 L4-hours per seed**, or **US$45–52** at the observed workspace effective rate (about US$1.058/hour). Two seeds: 84–98 L4-hours, US$90–104. The longer author-release schedule is closer to 61–70 L4-hours and US$65–74 per seed. These estimates are not spend limits and omit any unusual rebuild or retry. A 1,000-epoch VAE alone projects roughly 23–26 hours, so schedule it as at least two slices rather than counting on one Modal invocation. Parallel downstream arms would reduce elapsed time, not total GPU-hours. Shared-credit headroom while Coconut runs is insufficient for even one full-horizon seed. The existing hackathon package remains independent of this follow-up.

## ML Intern start prompt (English; not submitted)

> Start a new traceable follow-up for the official claim card for arXiv:2603.02337v5, Table 1 (class-conditional latent MNIST). Use the official paper and pinned public author code at 3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6. Produce a launch-blocking protocol checklist for one shared VAE and a 3.37M matched-control/NF/FM comparison. Reconcile Appendix I and released schedules, especially NF update units and FM training length. Specify the minimal optimizer/EMA/data state to resume each stage without changing its horizon, and a timing-only rule for choosing equal-latency operating points before computing independent decoded-image metrics. State which protocol details cannot be authenticated. Use at most three read-only public-source calls; no Jobs, sandboxes, GPUs, deployment, uploads, changes to a repository or claimed measurements. Return the protocol and stop after one response.

Sources: [Paper v5](https://arxiv.org/html/2603.02337v5) · [Pinned runnable upstream source](https://github.com/ahxmeds/preconditioned-flow-matching/tree/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6) · [bounded evidence](../evidence/table1/REPORT.md).
