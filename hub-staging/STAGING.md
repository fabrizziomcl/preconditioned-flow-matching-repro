# Private release checklist

This checklist is not permission to publish or submit. Official cutoff: **2026-12-13 23:59 AoE (2026-12-14 06:59 Lima)**. [Rules](https://huggingface.co/Neurips-2026-MLIntern-Repro) · [Organizer's optional reproducibility recommendations](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/discussions/11).

| Submission field | Working value |
| --- | --- |
| Paper | 2603.02337, v5, Table 1 latent MNIST |
| Main public Space | Unpublished. Use the `submission/` staging tree. |
| Verdict | **Inconclusive, preliminary**. The verified diagnostic runs do not establish or refute the scientific claim. Reassess if further results arrive. |
| Agent | OpenAI Codex / ChatGPT Dot; disclose any other agent actually used. |
| Public trace dataset | **Pending** approval, acceptance of the partial visible-session excerpt or a native project-specific export, and a live URL. Use the dataset staging card and offline sanitizer; a summary or training log is not a session trace. |
| Award | Explainer. Its required live URL is pending publication. |
| Ran on Modal | Yes for a reduced L4 diagnostic; do not describe it as the full comparison. Confirm how to represent this in the form if only diagnostic evidence is submitted. |
| Teammates | None supplied. Confirm before submission; do not guess. |
| Personal takeaway | **Participant writes this.** |
| Explainer personal README note | **Participant writes this.** |

## Evidence gates

- [x] Keep the paper figures separate from observed measurements.
- [x] Build the public-release file tree locally without publishing.
- [x] Cite exact source revision; include the single-command runner, configs, dependencies, and scope notices.
- [x] Stage actual CPU diagnostic sample grids (logs excluded here); stage the available Modal L4 diagnostic manifests, measurements, and benchmark settings separately.
- [x] Recovered and redacted all recorded Modal smoke/R3 stage logs, R1 wrapper, and R2 provider lifecycle. R1 and R2 had no experiment stage logs. Modal decoded grids and research-scale scores are not staged.
- [ ] Recheck all private working files and the staged tree for secrets, credentials, private names, links, and material unrelated to the reproduction. Tool redaction is not a substitute for manual review.
- [ ] Review the separately held partial STS file or obtain a native export. Confirm eligibility, obtain publication approval, and link the live Hub dataset.
- [ ] Confirm signed-in submission-form access, both live Space links, trace rendering, and category before submission.
- [ ] Fill the participant's two personal sections; get explicit approval before publishing or submitting.

## Re-stage later

See [reviewed evidence ingestion](REVIEWED-LOG-INGESTION.md). No trace or raw log files are checked in. Approved redacted Modal logs are staged separately from numerical results.

## Frozen candidate scope

[Exact runner and CLI settings](submission/reproduction/docs/CANDIDATE.md) mirror candidate f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5 and its approved scope. Candidate results and logs are not staged. All 17 CPU diagnostic logs passed a second review and are staged separately. No agent transcript, paid-launch control, or live Hub URL is staged.
