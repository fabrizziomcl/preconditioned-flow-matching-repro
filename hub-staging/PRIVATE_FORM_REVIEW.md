# Historical private handoff: PFM Table 1

> Superseded by the [project closeout](../docs/PROJECT_CLOSEOUT.md). The three listed Hugging Face artifacts are now public; the GitHub archive remains private. The form closed December 14 at 23:59 GMT (18:59 Lima); no receipt was confirmed. The checklist below records the earlier staging state and should not be acted on.

**All three Hub repositories are private. Nothing has been made public or submitted.** [Official form](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form) · [Official rules](https://huggingface.co/Neurips-2026-MLIntern-Repro). The cutoff is **December 14, 2026, 06:59 Lima**, i.e. December 13 at 23:59 AoE.

## Prepared submission

| Field | Prepared value |
| --- | --- |
| arXiv paper ID | **`2603.02337`**. Target: v5, Table 1 (class-conditional latent MNIST). |
| Verdict | **Inconclusive**. The comparison used two bounded seeds and independent decoded-image metrics. It does not establish Table 1 parity. |
| Experiments ran on Modal | **Yes**, one NVIDIA L4 per sequential scientific seed. |
| Reproduction Space | [Private staging root](submission/); paste the real live Hub URL only after approved publication. |
| Award / build entry | **Best explainer**; use the [interactive Explainer](explainer/) Space URL. Confirm the exact label in the live selector. |
| Agent used / trace URL | Codex assisted the reproduction executed on Modal. ML Intern in HuggingChat performed a later, read-only protocol audit. The official form source provides **Several agents**, as well as Codex and ML Intern individually. Use **Several agents**, with the adjacent disclosure below and the audit dataset link. Do not imply ML Intern drove the reproduction. |
| Personal takeaway | **Fabrizzio writes this**. |
| Teammates | None listed in the project record; confirm before submission. |

**Pasteable trace disclosure (not a personal takeaway):**  
“The two bounded replication seeds were run on Modal with Codex assistance. The linked redacted JSONL is the native trace of a later, read-only ML Intern protocol audit in HuggingChat. It did not control the original runs. We do not have the original training-session trace.”

**Trace status:** Proceed with the audit as the proposed trace under the participant's working assumption, not an organizer ruling. The challenge accepts ML Intern or another AI agent, requires a raw session trace in its session format, and does not explicitly confirm that a later audit can replace the reproduction trace. A passing automated checklist would not establish organizer acceptance. Keep the native unredacted export private.

## What's ready to review privately

- [Reproduction Space](submission/README.md): runnable per-seed commands, pinned dependencies and source revisions, two seeds, independent metrics and timing, redacted logs, inconclusive verdict. The provider control-plane log for an earlier cancellation was not retained.
- [Interactive Explainer Space](explainer/README.md): paired reference and reproduction readouts, decoded sample grids and the timing/quality comparison; locally tested; the private Hub build is pending verification.
- [Trace dataset card](trace_dataset/README.md) and [reviewed JSONL](https://chatgpt.com/library?file_id=libfile_86775f36d1188191bfeea1235435d43a&account_id=personal). The dataset card and sanitized JSONL have been uploaded to the private Hub dataset. SHA-256 `6ea3c2d5040ab285330d521fcc0b88d44393fb1f998cfef207e17d01fdacdf37`.
- [Private review ZIP](https://chatgpt.com/library?file_id=libfile_238f362793b08191bcdeed8af1cb16c8&account_id=personal) is the earlier dated bundle; use this branch's handoff as the authoritative release checklist. Do not upload the entire ZIP, staging folder or private Git repository.

## Verified private Hugging Face staging

The public profile is [fabrizziomcl](https://huggingface.co/fabrizziomcl). Verified under the signed-in personal account; do not paste private links into a final public submission:

| Purpose | Verified private ID | Hub URL |
| --- | --- | --- |
| Reproduction Space | `fabrizziomcl/pfm-table1-repro` | `https://huggingface.co/spaces/fabrizziomcl/pfm-table1-repro` |
| Interactive Explainer Space | `fabrizziomcl/pfm-table1-explainer` | `https://huggingface.co/spaces/fabrizziomcl/pfm-table1-explainer` |
| Redacted native audit trace dataset | `fabrizziomcl/pfm-ml-intern-audit` | `https://huggingface.co/datasets/fabrizziomcl/pfm-ml-intern-audit` |

Each Space has its root README, pinned requirements, a minimal launcher and an integrity-pinned `experiment.zip` containing the reviewed files for that Space only. The live evidence page links to both private Hub URLs, and the dataset's release candidate contains only the sanitized audit. Both private apps were verified live in a signed-in browser after switching to the official Static Space SDK. The free Gradio ZeroGPU runtime blocked CPU-only apps and the account did not permit CPU Basic downgrade. No paid compute was used. Verified reproduction links plus the two-seed report; verified the interactive Explainer defaults to scientific seed zero / G.7 anchor and its sample grid and quality controls work. The original experiment remains runnable from the downloadable archive. The dataset lists the sanitized JSONL and its card. Do not use `Protected` visibility as a substitute for private.

## Remaining: in release order

1. **Owner text and release approval.** Fabrizzio supplies the Explainer README personal note (why this concept, what confused him, how the app helps), the form takeaway, and confirms teammates. Approve the exact public files for the two Spaces and dataset; do not authorize broad publication of the GitHub repository.
2. **Review and publish three exact roots after approval.** Scan the intended payload for credentials, PII, private identifiers and unrelated raw material; confirm JSONL identity, intact tool call/result pairings, and the `format:agent-traces` dataset tag. Publish Explainer and trace dataset, then put their actual public URLs into `submission/evidence.json` (`explainer_url`, `agent_trace_url`) and publish the reproduction Space. Replace draft status text only in the public release copy; keep the trace disclosure. Do not include the private staging notes, native run exports, credentials or raw original trace. Use no paid hardware.
3. **Verify live/public and run the non-submitting form check.** From an anonymous session, open the exact Hub dataset and both Spaces, verify builds, decoded grids, both seeds, link targets and sample-size/verdict boundaries. Run the official form's check (not Submit), confirm agent/award selector and team details, save its checklist output, and fix only actual blockers. If trace or agent-field integrity cannot be represented honestly, stop and report the blocker rather than changing attribution.
4. **Submit and verify only with separate explicit approval.** Fill the official form, obtain approval, submit before the cutoff and save the recorded confirmation. A live Space or a passed check is not a submission. No new compute run is needed for this candidate package.

See [staging evidence checklist](STAGING.md) and [staged results](submission/results.json).
