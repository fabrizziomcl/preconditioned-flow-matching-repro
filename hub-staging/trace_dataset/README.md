---
tags:
  - "format:agent-traces"
  - "neurips-2026"
  - "arxiv:2603.02337"
---

# ML Intern protocol audit for Preconditioned Flow Matching

**Private release candidate.** This dataset card is staged for the [NeurIPS 2026 ML Intern Reproductions challenge](https://huggingface.co/Neurips-2026-MLIntern-Repro), paper [2603.02337v5](https://arxiv.org/abs/2603.02337v5), Table 1 (class-conditional latent MNIST).

## What the trace records

One post-run protocol audit performed by ML Intern in HuggingChat, after completion of the two bounded scientific seeds on Modal. It contains the actual prompt, three read-only tool calls and their three associated responses, and the resulting audit. The session did not run training, score images, launch Jobs, or produce the experimental measurements. It is not a reconstruction of the original agent session and is not offered as proof of GPU dispatch.

## Format and handling

`PFM-ML-Intern-audit-sanitized.jsonl` derives from HuggingChat's native single-session export using the [Chat UI serializer](https://github.com/huggingface/chat-ui/blob/f649f9687663c120baa8563f906a7b8aeb354351/src/lib/server/sessionTrace.ts) for the [Session Traces Format](https://huggingface.co/docs/hub/en/session-traces-format). Six email occurrences were redacted; the three call IDs and their result pairings were verified against the original. The original export remains private and is not part of the proposed dataset.

SHA-256: `6ea3c2d5040ab285330d521fcc0b88d44393fb1f998cfef207e17d01fdacdf37`.

The organizer has not confirmed acceptance of this later audit. Do not upload or publish this staging directory without the owner's explicit authorization and final privacy review.
