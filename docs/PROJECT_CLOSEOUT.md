# PFM Table 1 — Project closeout

**Closed on December 14, 2026 (Lima). Scientific verdict: inconclusive. Submission: no confirmed receipt.** The [official challenge](https://huggingface.co/Neurips-2026-MLIntern-Repro) extended the cutoff from December 13 to December 14 at 23:59 GMT (18:59 Lima). The [live form](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form) showed “closed” and a disabled Submit button when checked on December 14 at 22:18 Lima. This is a project archive, not a competition claim. No late submission is being pursued.

## What shipped

- [Reproduction Space](https://huggingface.co/spaces/fabrizziomcl/pfm-table1-repro): bounded protocol, pinned environment, results, redacted run evidence and rerun instructions.
- [Interactive Explainer](https://huggingface.co/spaces/fabrizziomcl/pfm-table1-explainer): decoded samples, quality/coverage and timing comparisons.
- [Redacted agent-audit dataset](https://huggingface.co/datasets/fabrizziomcl/pfm-ml-intern-audit): a later read-only ML Intern protocol audit. It is not the missing Codex training-session trace and was never confirmed as acceptable in its place.

The three Hub artifacts were published with approval. The source repository, native arrays, unsanitized material and checkpoints remain private. The person worked solo; no award or leaderboard ranking is claimed.

## Scientific conclusion

Two bounded class-conditional latent MNIST seeds compared enlarged unpreconditioned FM against NF and FM preconditioning near 3.37M parameters on Modal L4. NF improved decoded-image precision and was faster at the chosen sampler settings, but recall dropped in both seeds. FM worsened FID in both seeds. This is evidence of a precision–coverage and inference-cost tradeoff in our setup, not an exact replication or falsification of Table 1. Training, architecture, parameter-count reconstruction and sampling differences prevent that stronger conclusion. A timing-only equal-NFE sweep is not matched latency or equivalent generation quality.

Start with the [full report](FULL_REPLICATION_REPORT.md) and [verified tables](../evidence/table1/REPORT.md); use the [experiment ledger](EXPERIMENT_LEDGER.md), [one-pager](RESEARCH_ONE_PAGER.md) and [technical blog draft](TECHNICAL_BLOG_DRAFT.md) for detail.

## Changes for the next reproduction

1. **Capture the originating session before any compute.** Test export, redaction and a public preview from the same agent run; link agent actions to code revisions and run manifests. Keep any retrospective audit separate.
2. **Verify submission independently of artifact publication.** Record the official cutoff in local time and UTC, run the live checker before the last day, leave the participant-authored takeaway to the participant, and store the submission receipt. Public Spaces and a passing preflight are not proof of submission.
3. **Freeze exact and bounded recipes separately.** Pin upstream and local revisions, resolve solver and metric ambiguities before full runs, and track parameter, sample-size and hardware differences. Preserve interim stage checkpoints and failure receipts so recovery does not silently alter the experiment.
4. **Report quality and actual end-to-end cost together.** Separate setup, preconditioner fit, latent transformation, sampling, inverse map and decoding. Compare matched hardware and wall time, rather than treating NFE as interchangeable across methods.

No additional compute or publication is required to close this entry.
