---
tags:
  - "format:agent-traces"
  - "neurips-2026"
  - "arxiv:2603.02337"
---

# Agent-session traces for latent MNIST reproduction

This is a private staging card, not a published dataset and not a session trace. Do not upload this card alone as evidence.

1. Obtain a project-specific export of the actual Codex work used for this reproduction. Native Codex JSONL is supported by the [Hub trace viewer](https://huggingface.co/docs/hub/en/agent-traces). If the original harness offers a native export, use it rather than rewriting the transcript.
2. Run `python review-tools/sanitize_trace.py exported-project.jsonl reviewed-candidate.jsonl` from the private staging root. This creates a separate review copy. Review every record for unrecognized secrets, image content, private conversations and file paths, personal references, and other unrelated material. The sanitizer is a first pass, not proof that a trace is safe.
3. If the trace is genuinely tied to this work and passes review, stage the reviewed JSONL beside this card, then verify the public dataset and trace viewer only after explicit approval to publish. If no authorized export is available, the official trace requirement remains open. Do not substitute training logs, an invented transcript, or a written summary as the agent trace.

Challenge: [ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro). Paper: [arXiv:2603.02337v5](https://arxiv.org/abs/2603.02337v5).

## Partial visible-session excerpt (fallback)

If no project-specific native export is available but a vetted set of actual user-visible project messages is, `review-tools/session_excerpt.py` converts exact selected messages to the [Session Trace Simple Format](https://huggingface.co/docs/hub/main/session-traces-format). The input is a JSON array of `{"role":"user"|"assistant","content":"exact text","timestamp_ms":optional}` in original order; do not supply private tool calls, invented messages, or summaries. Apply any explicit redactions and manually review the output. The file must stay labeled as a partial excerpt, not a complete raw session, and should not be presumed enough for eligibility without organizer confirmation.

## Repository boundary

No agent transcript is stored here. A partial user-visible excerpt was prepared for private review outside GitHub and is not approved for publication. The submission's dataset URL remains blank.
