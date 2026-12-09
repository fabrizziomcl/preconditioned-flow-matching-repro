# Aggregate the recovered Table 1 candidates

This is the result-verification path, not a GPU launch command. Keep each export under its native run ID. Preserve the original interrupted attempt separately. Do not pass it as a completed candidate.

```bash
python scripts/aggregate_candidate_results.py \
  --candidate /path/to/pfm-candidate-20261209-recovery-s0 \
  --candidate /path/to/<native-seed-1-run-id> \
  --output-dir /path/to/private-report
```

The two native exports must come from the approved bounded recipe, share the exact pinned runner revision, and contain a complete wrapper, independent-quality anchor, and timing-only sweep. This recovery variant uses launcher commit `88d2d94388ff1383b2e89e9587cd046dc3732f76`. The script compares actual anchor and sweep runner signatures, not filenames alone. It does not mix runners across seeds. The original same-runner legacy pair is still accepted under the previous criteria. An unsupported runner, invalid resume lineage, conflicting provenance, or missing required evidence returns exit code 2 in strict mode. Use `--allow-preliminary` only to review evidence with an explicit incomplete label; it cannot generate paired deltas on partial evidence.

For a resumed seed 0, the wrapper, anchor, final manifest and completed shared VAE row must agree. The source is `pfm-candidate-20261209-s0`, interrupted during VAE, with a pinned safe-load checkpoint at epoch 46. Both original checkpoint SHA-256 digests are independently pinned. The CSV digest is linked consistently by the originating recovery wrapper/runner, but the aggregator does not download or independently inspect that original CSV. Before release, keep the original run evidence or screened excerpts for audit. GPU bitwise equivalence across containers was not verified.

The JSON separates the original 4434.954698295 s of VAE-stage wall time, current VAE wall time and their combined total including replay. The original **whole attempt** posted gross cost was USD 1.32921594 in Modal billing for 2026-12-09 UTC, app `ap-V68p3kA9wiuMtW6TfOwnjd`. This is neither a VAE-only billing allocation nor net out-of-pocket cost. Add future official charges separately when available. Training wall time and gross charges do not change inference latencies or independent image scores.

```bash
python -B -m unittest discover -s tests -p 'test_aggregate_candidate_results.py' -v
```

The fixtures use synthetic numbers, not reproduction results.
