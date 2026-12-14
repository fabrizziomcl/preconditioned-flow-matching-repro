# Private release checklist

This checklist is not permission to publish or submit. Official cutoff: **2026-12-13 23:59 AoE (2026-12-14 06:59 Lima)**. [Official rules](https://huggingface.co/Neurips-2026-MLIntern-Repro) · [Submission form](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form).

| Submission field | Current evidence / next action |
| --- | --- |
| Paper | 2603.02337, v5, Table 1 latent MNIST |
| Reproduction Space | Private [staging tree](submission/README.md); live URL pending approval |
| Verdict | **Inconclusive** under the bounded independent two-seed protocol. [Verified report](submission/reproduction/evidence/table1/REPORT.md) |
| Agent | Declare the actual agents used. ML Intern ran a later, genuine protocol-only audit; Modal ran the two scientific seeds. Do not describe the audit as driving the runs. |
| Agent trace | A native HuggingChat ML Intern export of the later protocol audit was recovered and converted with the HuggingChat exporter to a redacted JSONL. All three tool calls and results match the native export. It did not drive the original Modal experiments; organizer acceptance remains unconfirmed. The trace is private; no dataset URL exists. See the [trace staging card](trace_dataset/README.md). |
| Build award | **Explainer** (official award: **Best explainer**). [Staged app](explainer/README.md); live URL pending. |
| Ran on Modal | Yes. Both scientific seeds ran on one NVIDIA L4 each, sequentially. |
| Teammates | None verified. Confirm whether anyone should be listed. |
| Explainer README personal note / form takeaway | Fabrizzio writes both. |

## Evidence and release gates

- [x] Both scientific seeds staged with independent decoded-image metrics, paper reference values, decoded grids, solver timings and a bounded-protocol verdict.
- [x] Candidate commands, exact executed code revision, upstream pin and provider setup documented.
- [x] Staged 76 redacted durable wrapper/stage logs: 36 per completed seed and four from the cancelled attempt. Earlier engineering logs remain separate. The earlier cancellation's provider control-plane events are not included.
- [x] Verified both apps locally with Python 3.11 and Gradio 5.49.1; both responded over HTTP and the Explainer rendered its initial scientific selection and passed both seeds at the anchor and all three equal-NFE points. This does not verify a live Hub build. See [the local test](review-tools/check_spaces.py).
- [x] Document the scope of the redacted evidence: use the staged results and manifests for review, and the [pinned recovery adapter against the original native runs](submission/reproduction/README.md#review-the-evidence-or-regenerate-the-historical-report) to reaggregate historical outputs privately. Neither stage reruns image metrics.
- [x] Recover and verify the native export for the later ML Intern protocol audit, then prepare a redacted JSONL. Preserve it separately from the scientific run evidence.
- [x] Prepare the later audit as the proposed trace under the participant's working assumption; no organizer acceptance was verified. See the [private handoff and disclosure](PRIVATE_FORM_REVIEW.md).
- [ ] Obtain the owner's Explainer note, personal takeaway, teammate confirmation and explicit release approval. Review the exact public payload for privacy.
- [ ] After release approval: publish only the two Space roots and redacted trace dataset, update references, test anonymously, and run the official form's check without submitting. Verify the exact agent/build fields; do not infer acceptance from a passed check.
- [ ] Obtain separate submission approval, file before the cutoff and save the recorded receipt.
