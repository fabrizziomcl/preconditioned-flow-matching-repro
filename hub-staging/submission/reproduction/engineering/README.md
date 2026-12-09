# L4 engineering report: smoke, failed starts, and calibration R3

**Engineering only.** These runs validate parts of the execution path and timing instrumentation. They did not establish or refute the Table 1 claim. Preliminary verdict: inconclusive.

| Run | Outcome | Archived logs |
|---|---|---|
| [Modal smoke](../runs/modal-l4-smoke/) | All 13 stages completed; 20 generated images per variant, diagnostic metrics only | All 13 stage logs plus wrapper |
| [R1](r1/) | Shell initialization blocked by CRLF before experiment stages | Wrapper status and log; no stage logs existed |
| [R2](r2/) | Remote module import failed before wrapper initialization | Provider lifecycle log, 397 lines. No wrapper, manifest, or stage logs existed |
| [R3](../runs/modal-r3-calibration/) | Ten real-shape calibration stages complete; wrapper elapsed 137.403 s | All ten stage logs plus wrapper |

R3 used an NVIDIA L4, shared VAE, the exact candidate architectures, capped training updates, bounded validation, and one FM cache batch. It generated 130 examples per variant for timing, not quality evaluation. The default short budget used 12 RK4 steps for the primary solve and a further 12 for the FM inverse only. Main and inverse ODE NFEs are listed separately; direct NF inversion still incurs latency. Timing is not matched on total NFE. The staged engineering artifacts contain no decoded grids, weights or independent quality metrics for R3.

| Variant | Main ms | Inverse ms | Decode ms | End-to-end ms | Main + inverse ODE NFE |
|---|---:|---:|---:|---:|---:|
| Enlarged baseline | 167.49 | 0.00 | 29.84 | 196.39 | 48+0 |
| NF | 97.67 | 4.59 | 27.46 | 120.79 | 48+0 |
| FM | 94.79 | 85.36 | 26.99 | 200.16 | 48+48 |

All rows use inference batch 128 on one L4. Median per-stage and end-to-end measurements are separate, so component medians need not sum to the end-to-end median. These numbers are not full-budget speeds or proof of statistical performance.

| Calibration stage | Status | Wall seconds |
|---|---|---:|
| prepare_mnist | complete | 0.686 |
| shared_vae | complete | 27.146 |
| matched_flow | complete | 10.320 |
| matched_common_sampling | complete | 4.592 |
| nf_preconditioner | complete | 7.748 |
| nf_flow | complete | 8.487 |
| nf_common_sampling | complete | 3.725 |
| fm_preconditioner | complete | 10.495 |
| fm_flow | complete | 7.807 |
| fm_common_sampling | complete | 4.286 |

## Hygiene and scope

Redacted review copies only; no raw/provider identifiers, account details, local paths, credentials, trace JSONL, or binary model artifacts. Line order and line counts were preserved by the added redaction pass. Source archive digest: `4b4d0c05553dd56ed9dcd2f60f0461b915f4960f26cec3204fd3f893a0ea7c28`. Numbers do not imply completed training or an eligible submission.
