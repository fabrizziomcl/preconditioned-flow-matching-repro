# Private Hugging Face staging review

Review the [submission Space](submission/README.md), [Explainer](explainer/README.md), [results](submission/results.json), [one-command runner](submission/reproduction/README.md), and [release checklist](STAGING.md). Diagnostic CPU and Modal results are kept separate from paper reference values. The verified two-seed bounded comparison is inconclusive.

Reviewed, redacted Modal smoke and calibration logs are available in the [engineering evidence](submission/reproduction/engineering/README.md). No raw logs or agent transcripts are checked in. All 17 CPU diagnostic logs were also reviewed and staged. The trace dataset card is not a dataset link; nothing has been published to Hugging Face or submitted.

[Ingest reviewed evidence](REVIEWED-LOG-INGESTION.md).

- [Frozen bounded comparison and CLI](submission/reproduction/docs/CANDIDATE.md) · [machine-readable settings](submission/reproduction/candidate-plan.json)
- [Optional free Static Spaces fallback](static-fallback/README.md), separate from the Gradio versions. Form acceptance of a static reproduction Space is not verified.
