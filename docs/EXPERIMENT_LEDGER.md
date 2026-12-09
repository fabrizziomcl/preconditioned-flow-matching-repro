# Experiment ledger — private evidence index

See the [complete report](FULL_REPLICATION_REPORT.md) for the protocol, all six published Table 1 rows, benchmark design, and verdict policy. Entries here record engineering facts and candidate status, not reproduced paper numbers. All pending fields are intentionally blank. The [private staging evidence snapshot](https://github.com/fabrizziomcl/preconditioned-flow-matching-repro/tree/6369c2f37a4e17fe9e14a227d51c81747ed1aea0/hub-staging) contains the engineering manifests, logs and staged report; those artifacts are not public submission evidence.

## Activity / run family

| Run / exact app ID | Provider and purpose | Recorded outcome | Evidence status |
|---|---|---|---|
| CPU smoke | Local CPU, three-variant plumbing | Completed reduced training, inversion, decoding and smoke-only DCT metric path | Engineering only; not Colab, no GPU inference evidence |
| Colab Pro smoke | Requested first GPU environment | No completed Colab experiment verified in this ledger | Do not claim Colab execution or treat the fallback result as Colab |
| `ap-l7EsaYuzfa2LlEkJoae50I` | Modal L4, reduced CUDA smoke | 13 stages; wrapper 45.415 s; matched/NF/FM median batch-10 end-to-end 13.117/17.777/23.520 ms, with 8 main NFEs and FM +8 inverse | Engineering only; sample/count/training scale not comparable to Table 1 |
| R1 `ap-2qVLwwZzzh6YMzYHuLdwjM` | Modal L4 calibration attempt | Setup Bash script failed on CRLF line endings before training | Retain full sanitized failed log separately; no fit or valid calibration result |
| R2 `ap-UqnHoj3EhMMguTkoTVBy7I` | Modal L4 calibration attempt | Failed during hydration/setup before training | Retain full sanitized failed log separately; no fit or valid calibration result |
| R3 `ap-t02VPqTX1dnFqhFHkMTb8t` | Modal L4, capped release-shape calibration | 10/10 stages; wrapper 137.403 s; stopped after completion without a remaining run; no scientific evaluation | Calibration only; see report for stage times + arithmetic, never adopt these checkpoints or publish calibration quality |
| `ap-Vr9LgdriSSad09iv52MxR5` | Modal L4, full-shape CUDA preflight at reduced fitting/evaluation budgets | 742.537 s wrapper, stopped with zero live containers, provider-posted gross USD 0.22006930. Six train chunks and G.7 evaluation finished; same frozen Inception hash, same 100-image reference, 100 decoded images per arm, finite metrics | Engineering only. Zero precision/recall scores are not interpretable at this scale; do not use for Table 1 or candidate evidence |
| `pfm-candidate-20261209-s0` | Planned Modal L4, train seed 0, sample/reference seed 42 | Dispatched once: [Modal `ap-V68p3kA9wiuMtW6TfOwnjd`](https://modal.com/apps/fabrizziomcl/main/ap-V68p3kA9wiuMtW6TfOwnjd); provisioning, pending VAE; no scientific result | Pinned f9af, 16 h ceiling, one L4, hard 4 CPU/16 GiB, no retries |
| `pfm-candidate-20261209-s1` | Planned Modal L4, train seed 1, sample/reference seed 42 | Not started | Requires seed 0 completion, budget clearance, and zero live tasks |

R3: five updates per training stage, one excluded as warmup. Steady medians in s/update at real training shapes: VAE (256) 0.36010; enlarged main (4,096) 1.23110; NF preconditioning (4,096) 0.73195; NF main (4,096) 0.95622; FM preconditioning (1,024) 0.23068; FM main (1,024) 0.05328. End-to-end batch inference timing medians at 128 images were 196.39/120.79/200.16 ms for enlarged/NF/FM; 48 main NFEs each, FM plus 48 inverse. These figures are engineering diagnostics and exclude model load and host/file I/O. Native projection ~62.57 model+optimizer hours before overhead is not an actual run total.

## Candidate evidence to attach for each seed

| Required item | Seed 0 | Seed 1 |
|---|---|---|
| Verified remote app ID, terminal state and exact phase outcome | Pending | Pending |
| Repository SHA, upstream SHA, environment lock, GPU model/interface, wall clock/cost | Pending | Pending |
| Resolved caps and actual budget, per-stage counts/times/setup/cache; profile and stop reason if interrupted | Pending | Pending |
| Data and shared VAE checkpoint SHA-256; active per-method counts and final checkpoint SHA-256 | Pending | Pending |
| Anchor evidence: 3,000 decoded examples per method and fixed 3,000 real references; linked manifest and split warning | Pending | Pending |
| Independent Inception Fréchet, RBF MMD², feature precision/recall and paired contrasts | Pending | Pending |
| Same-L4 benchmark: main/inverse/decode and end-to-end/time/throughput/steps/NFE, no quality attached to timing-only sweep | Pending | Pending |
| Successful and failed logs, including any incomplete candidates; sanitized publication copy with separate approval | Pending | Pending |
| Seed-dependent deviations/uncertainty and defensible verdict | Pending | Pending |

For each completed method record the actual variant checkpoint index, variant/sample/feature seeds, observed counts, inputs, and validated output hashes; check all 3 candidates share the VAE hash **within that seed**. A completed anchor can be reported separately if a subsequent timing sweep fails. If only one seed completes, report that seed and leave missing cells empty. Never use a calibration result or a paper reference value to backfill a candidate row.

## Result table shell — no values asserted

| Training seed | Method | Params (validate in manifest) | Independent Fréchet ↓ | MMD² raw ↓ | Precision ↑ | Recall ↑ | End-to-end ms / batch | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Enlarged no preconditioner | 3,372,427 | — | — | — | — | — | Pending |
| 0 | NF | 3,374,401 | — | — | — | — | — | Pending |
| 0 | FM | 3,372,390 | — | — | — | — | — | Pending |
| 1 | Enlarged no preconditioner | 3,372,427 | — | — | — | — | — | Pending |
| 1 | NF | 3,374,401 | — | — | — | — | — | Pending |
| 1 | FM | 3,372,390 | — | — | — | — | — | Pending |

Record G.7-inspired results here only. Put matched-NFE timing-only points in their own table. No final evidentiary verdict, public code/logs/trace or form submission is asserted. The public Hub trace, reproduction Space and Explainer require separate approved release; the user writes the form takeaway and Explainer's personal README section.
