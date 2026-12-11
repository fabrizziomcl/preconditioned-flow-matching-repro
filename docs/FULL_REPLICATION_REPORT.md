# Preconditioned Flow Matching: MNIST Table 1 replication report

**Status:** both bounded research seeds complete; verdict **inconclusive**. See the [verified two-seed result](../evidence/table1/REPORT.md), [machine-readable evidence](../evidence/table1/results.json) and [gross Modal cost](../evidence/table1/billing.json). The bounded two-seed comparison is inconclusive under the frozen all-metric rule. Both learned arms increased precision and decreased recall on both seeds. NF reduced MMD squared on both and was faster at the anchor, but the FID change reversed sign. FM worsened FID and MMD squared on both. Neither verifies nor falsifies the original Table 1 claim.

## 1. Claim and test

The [official card for arXiv:2603.02337](https://neurips-2026-mlintern-repro-papers.static.hf.space/index.html#2603.02337) ([machine-readable card](https://neurips-2026-mlintern-repro-papers.static.hf.space/data/p/2603.02337.json)) targets Table 1 of [Preconditioned Flow Matching v5](https://arxiv.org/abs/2603.02337v5). The test is whether, in class-conditional latent MNIST generation, learned preconditioning yields better decoded images than enlarging an unpreconditioned generator to the same total capacity, and whether the two learned transforms trade generation quality and coverage against different inference costs. The card asks for independently measured decoded-image metrics and complete transformation costs. Equal parameter count does not imply equal training steps, FLOPs, or latency. The card does not supply a numerical grader, seed uncertainty for Table 1, or complete GPU-hours.

Directional hypotheses, evaluated within the same training seed and at the same inference anchor:

- Relative to the enlarged control, both learned transformations reduce decoded-image FID and MMD and improve precision/recall. Report each signed difference separately, even when some move against prediction.
- Within learned variants, NF favors FID/MMD and FM favors precision/recall. The ranking of measures answers different questions and is not collapsed to one score.
- The direct NF inverse contributes latency despite adding no ODE NFE; the FM inverse adds another ODE solve. The hardware timings, not parameter counts or total NFE alone, determine the end-to-end cost ordering.

## 2. Published reference (not measurements from this project)

| Method in [paper Table 1](https://arxiv.org/html/2603.02337v5#S5.T1) | Parameter-matched in paper | Params | FID ↓ | MMD × 10⁻³ ↓ | Precision ↑ | Recall ↑ |
|---|---|---:|---:|---:|---:|---:|
| No preconditioning | No | 2.32M | 5.97 | 77.10 | 0.5774 | 0.2856 |
| No preconditioning (enlarged control) | Yes | 3.37M | 5.42 | 75.46 | 0.5869 | 0.2618 |
| ZCA whitening | No | 2.32M | 4.20 | 6.25 | 0.6022 | 0.3107 |
| ZCA whitening (enlarged generator) | Yes | 3.37M | 4.02 | 7.02 | 0.6117 | 0.2885 |
| Learned normalizing flow (NF) | No | 3.37M | 2.74 | 2.95 | 0.7271 | 0.3561 |
| Learned flow matching (FM) | No | 3.37M | 3.98 | 3.02 | 0.8440 | 0.5486 |

“Yes” marks enlarged baselines in the paper's column. The learned rows already include both generator and preconditioner; the shared VAE is not part of those parameter totals. The published MMD display multiplies the source quantity by 1,000; e.g., 75.46 means 0.07546 on its native scale. Optional small/ZCA results were not commissioned in the bounded candidate.

## 3. What is authoritative and what changed

| Source / path | What it establishes |
|---|---|
| [v5 §5 / Table 1](https://arxiv.org/html/2603.02337v5#S5.T1), [Appendix I / Table 9](https://arxiv.org/html/2603.02337v5#A9.T9) | Published target and selected training settings. Exact enlarged architecture, original checkpoints, evaluation preprocessing/reference, and the exhaustive evaluation settings are not fully disclosed. |
| [v5 Appendix G.7 / Table 4](https://arxiv.org/html/2603.02337v5#A7.T4) | Published point at 60 main NFEs; NF uses one direct inverse, FM uses 60 additional inverse NFEs. Its plain FM comparator is the 2.32M model, not Table 1's enlarged control. |
| [Claim-card upstream revision](https://github.com/ahxmeds/preconditioned-flow-matching/tree/12b8d7722c01a709447cbc11d893e218b1f31793) | Only project-page assets/build scripts, not runnable MNIST training or weights. |
| [Runnable author source pinned for this project](https://github.com/ahxmeds/preconditioned-flow-matching/tree/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6) ([compare revisions](https://github.com/ahxmeds/preconditioned-flow-matching/compare/12b8d7722c01a709447cbc11d893e218b1f31793...3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6)) | Later release, including MNIST recipes, implementation, and checkpoint logic. It is not asserted to be the original experiment's code or checkpoints. |
| Private candidate code + run manifests | Executed configuration, checkpoint/data identities, actual device, logs, timing and metrics. Record the exact source SHA for both training seeds. |

### Shared architecture and metric boundary

Train a class-conditional generator on the 64-D mean latents of one VAE **shared across the three methods within each training seed**. Upstream VAE: ResNet-style encoder/decoder with GroupNorm and SiLU, reconstruction MSE + perceptual term + 0.05 KL, 128 base channels, two residual blocks, batch 256; pin the VAE checkpoint SHA-256. The upstream preconditioned generators and small baseline use a time- and class-conditioned seven-convolution width-256 field, 2,315,585 trainable parameters. The exact released counts are NF 1,058,816 additional parameters, FM 1,056,805 additional parameters. The independently constructed enlarged control changes the unpreconditioned field to width 311 and final hidden width 84, yielding 3,372,427 active parameters; NF total 3,374,401, FM total 3,372,390. This matches the reported 3.37M to paper rounding, is within 0.06% of both totals, and adds no unused padding.

The NF transformer is a class-conditioned eight-layer RealNVP (hidden width 256); fit by Gaussian negative log likelihood with the log determinant, transform the latent during generator training, apply the direct inverse, then decode. The FM transformer is a separate width-169 class-conditional field; fit it, solve its reverse ODE on source latents (Euler 300 steps in the pinned recipe), cache the transformed latents, train the generator, then solve the learned transform in the inverse direction before VAE decoding. The main generator uses sine/cosine interpolation. The no-preconditioning variant has no inverse stage. See [pinned MNIST code](https://github.com/ahxmeds/preconditioned-flow-matching/blob/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6/src/preconditioned_flow_matching/mnist.py) and [MNIST YAML](https://github.com/ahxmeds/preconditioned-flow-matching/tree/3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6/configs/mnist).

### Limits, schedules, and deviations

| Quantity | Paper Appendix I | Pinned author release | Approved bounded candidate |
|---|---|---|---|
| Shared VAE | Architecture/loss given; original checkpoint not authenticated | 1,000 max epochs | 100 epochs per seed |
| Main baseline and NF | 1,000 epochs; Adam, 2e-4, batch 4,096 | 1,000 epochs; same nominal LR/batch, variant-specific time law | 250 epochs each |
| Main FM | 1,000 epochs; Adam, 1e-3, batch 1,024 | 3,000 epochs; Adam, 1e-3, batch 1,024 | 250 epochs |
| NF preconditioner | 450 epochs; Adam, 2e-4, batch 4,096 | 75,000 updates; AdamW, 2e-4, constant LR, batch 4,096 | 15,000 updates |
| FM preconditioner | 650 epochs; Adam, 1e-3, batch 1,024 | 1,000 epochs; Adam, 1e-3, batch 1,024 | 250 epochs |
| Generated images | Exact Table 1 count unconfirmed; G.6 reports 50k for the ablation | Sampling default 50,000 | 3,000 balanced per method/seed (300 per digit); 130 only for separate timing sweep |
| ODE sampling | G.7: 60 main; FM adds 60 inverse | Base/NF 600 steps, FM 300 main + 300 inverse; NF's main solver differs | Harmonized 15 RK4 main steps; FM adds 15 inverse, i.e. 60 + 60 NFEs |

Record actual batch sizes, effective update counts, optimizer/scheduler overrides, chosen checkpoint index and any change to warm-up/precision. Under a single process, pinned full-size batches and upstream drop-last behavior, the **planned** optimizer counts for the candidate are 23,400 VAE training updates plus validation (60k train / 256), 4,250 each for enlarged/NF main (70k / 4,096), 15,000 NF preconditioner, 17,000 FM preconditioner, 17,000 FM main (70k / 1,024), per seed. These are arithmetic, not logged completion. A shorter cosine horizon changes the learning-rate trajectory; do not call it identical to a partial full run. Release NF's main time sampling is Beta(1, 0.7), with extra weight at late time, unlike the default Beta(2, 2). Variant-wise optimizers, sampler differences and selection rules are potential confounds; use exact resolved settings in the evidence and do not use the word compute-matched except when identifying the paper's parameter-match label.

## 4. Independent evaluation and validation

Run [the independent evaluator](../scripts/evaluate.py) on the decoded grayscale digits, not on latent vectors. The current scientific evaluator repeats grayscale to RGB and uses the pinned torchvision ImageNet Inception-v3 weights (`IMAGENET1K_V1`; log the verified SHA), torchvision weight transforms, and 2,048-dimensional pre-classifier/avgpool features. This is *our Inception-feature Fréchet distance*, not a claim about the paper's feature model. VAE features and smoke-only 49-D DCT features are not mixed with it. Draw a fixed seed-balanced real MNIST-test reference without replacement and balance generated samples by **conditioning label**, not by classifier output. Persist the selection and pixels hashes. Report only the actual reference/generation counts from the evaluation manifest.

1. FID is Gaussian Fréchet distance on features, with unbiased covariance and float64 PSD/singular-value numerics; no finite-sample correction. Keep counts fixed across comparisons.
2. MMD is an unbiased U-statistic for **MMD²**, with a single Gaussian RBF whose bandwidth is the median positive real-only pairwise distance over 16,384 seeded sampled pairs. Negative estimates can occur and are retained. Record raw MMD² and optionally ×1,000 separately; the authors' Table 1 MMD kernel/estimator is unknown.
3. Precision and recall use [Kynkäänniemi et al.](https://proceedings.neurips.cc/paper/2019/hash/0234c510bc6d908b28c70ff313743079-Abstract.html) closed-ball feature-manifold membership with exact Euclidean k-NN, `k=3`, and excluded self in the radius calculation. Precision is the generated fraction inside the real manifold; recall is the real fraction inside the generated manifold.
4. Record one result per method per completed seed, paired contrasts within each seed, the mean and range across two seeds only if both complete. Do not infer a robust confidence interval from two runs; a within-run resampling range is a distinct estimator. Validate metric plumbing with known synthetic edge cases and identical/shifted features; keep raw numeric logs.
5. **Leakage:** upstream VAE selects on test reconstruction; its latent-flow and preconditioner training uses official train + test. The official test images here are an evaluation reference but **not held out** from generator training. A genuine held-out sensitivity would train/select only within a train-derived split and reserve official test completely; it is separate work. Never call the candidate held-out or claim exact Table 1 parity.

## 5. Compute and inference design

- Record per-stage duration, sample/update totals, peak memory, wall time and logs for shared VAE, latent work, preconditioner fitting, main generators, checkpointing, generation and metrics. Distinguish the shared VAE from each method's incremental cost. FM latent cache is a one-time measured component; upstream NF encoding/transform is in the training loop, so avoid counting it twice. Device component timers may nest.
- Train all core variants first at each seed before optional sweeps. At the G.7-inspired fixed budget run 15 main RK4 steps each, 15 FM inverse steps, one direct NF inverse and no control inverse. This tests a published NFE operating point **on the enlarged control**, not Table 4 exactly.
- With same L4 type, precision, checkpoint provenance, batch size and noise/labels, time generation, inverse and decode independently, plus end-to-end with synchronized GPU work. NF inverse still evaluates all eight couplings, though ODE NFE is zero. Report actual synchronization, warm-ups, repetitions, median, tail statistics only if measured, throughput, total NFE, and exclusions. The implementation excludes warm-up, model loading, host transfer, initial noise generation and file I/O from end-to-end inference.
- Keep the 130-output sweep separate from the 3,000-image quality anchors. Compare equal total NFE (labeled as such) and actual measured time/throughput only where observed configs overlap. Do not plot quality for timing-only sweep points or claim matched latency by equating NFE. If measuring quality at an overlapping latency in a follow-up, fix the operating point before inspecting quality and generate the same count across methods.
- Hard stop is the approved per-run wall time, credit exposure and artifact deadline, not an automatic resumption. Select conservative run ceilings based on R3's model+optimizer timings **plus** validation, FM cache, data and I/O, EMA, model/stack setup, evaluation, checkpoints and a contingency margin. Do not equate a model-only projection or calibration timer with incurred GPU-hours, spend, or final run success.

### Verified engineering observations and time projections

The [private evidence staging snapshot](https://github.com/fabrizziomcl/preconditioned-flow-matching-repro/tree/6369c2f37a4e17fe9e14a227d51c81747ed1aea0/hub-staging) records the successful single-L4 wiring smoke and the R3 L4 calibration. Neither produces candidate-quality evidence. The CUDA smoke completed 13 stages in 45.415 s of wrapper wall time. At batch 10 and 8 main NFEs, median end-to-end batch times were 13.117 ms (enlarged), 17.777 ms (NF), 23.520 ms (FM; 8 more inverse NFEs). Tiny smoke VAE/data/update limits differ from the candidate. Do not benchmark variants or extrapolate scientific outcomes from these points.

R3 completed 10/10 stages in 137.403 s of wrapper wall time. It used the real model shapes and release batch sizes, five optimizer steps per train stage with the first excluded from steady medians, one capped VAE validation/cache batch and no scientific metrics. The FM flow training proxy repeated the small cached set. At batch 128, 48 main NFEs (FM +48 inverse), median end-to-end timings were 196.39 ms (enlarged), 120.79 ms (NF), 200.16 ms (FM); these are calibration diagnostics from non-candidate checkpoints, not final results.

| R3 training stage | Actual batch | Steady median sec/update | Candidate update arithmetic/seed | Approx. model+optimizer hours/seed |
|---|---:|---:|---:|---:|
| Shared VAE | 256 | 0.36010 | 23,400 | 2.341 |
| Enlarged main | 4,096 | 1.23110 | 4,250 | 1.453 |
| NF preconditioner | 4,096 | 0.73195 | 15,000 | 3.050 |
| NF main | 4,096 | 0.95622 | 4,250 | 1.129 |
| FM preconditioner | 1,024 | 0.23068 | 17,000 | 1.089 |
| FM main | 1,024 | 0.05328 | 17,000 | 0.252 |
| **Totals, not billing** | | | | **9.31 h/seed; 18.63 h serial for both seeds** |

These are stagewise linear extrapolations from very few observations, not hard bounds. Native released horizons project ~62.57 h before overhead in the same calibration method. Neither projection includes validation, FM cache preprocessing, checkpoint/EMA/volume activity, launch/setup, evaluation, or billing overhead. The private staged candidate launcher targets seed 0 then seed 1 with one L4 lease, fixed sample/reference seed 42, per-stage stop times, up to 16 elapsed container hours per seed including a shutdown reserve, no automatic retry, all variants trained before quality evaluation, and the timing sweep gated on valid complete anchor evidence. The stage ceilings are guards, not promises of completion or permission to widen the budget.

### Full-shape CUDA preflight (engineering only)

Modal application `ap-Vr9LgdriSSad09iv52MxR5` completed and stopped with zero live containers. Wrapper wall time: **742.537 s**; provider-posted gross usage: **USD 0.22006930** (not net spend or an estimate of a candidate seed). It exercised six full-shape training chunks using reduced optimization budgets and the separate Appendix G.7-inspired evaluation path:

| Preflight stage | Observed wrapper stage time |
|---|---:|
| Shared VAE | 127.62 s |
| Enlarged main | 45.40 s |
| NF preconditioner | 31.07 s |
| NF main | 41.17 s |
| FM preconditioner | 41.36 s |
| FM cache + main | 320.58 s |
| G.7-inspired evaluation | 71.42 s |

The evaluator returned finite values for all three arms with 100 decoded and 100 reference images per arm, the same frozen Inception weights hash, and the same reference selection. Zero precision/recall scores at this engineering-only scale are not interpretable for the Table 1 claim. These observations confirm the CUDA code path, evaluation setup and cache/measurement plumbing; their reduced fitting and scoring budgets do not establish quality, coverage, a candidate runtime, or any reproduction verdict. They do not populate any candidate metric cell.

### Completed research runs and cancellation lineage

The initial seed-0 attempt was cancelled while training the shared VAE and is **not** a completed comparison. The recovery reused the completed epoch-46 VAE checkpoint; the cost ledger includes the work already done and repeated work. Both the recovered seed 0 and the fresh seed 1 are complete under the bounded protocol. The [verified result ledger](../evidence/table1/REPORT.md) and [billing record](../evidence/table1/billing.json) supersede the earlier dispatch status. Posted gross usage for the project was **US$22.40853442** including the pilots and the cancellation; that is not the price of two clean reruns.

### Offline evidence cross-check (2026-12-11 UTC)

The two scientific run records are identical in the [repository ledger](../evidence/table1/results.json) and the [submission results](../hub-staging/submission/results.json); the embedded reproduction ledger is byte-identical to the repository ledger. Across both seeds, the six quality anchors used 3,000 decoded images and 3,000 references per arm. The 18 timing-only cells match the declared 60, 120 and 240 **total** ODE NFEs across all three arms and both seeds; their main and inverse NFEs add up to the stated budgets. The anchor and sweep answer different questions. Recomputing paired contrasts and the medians of five saved anchor timings from the frozen evidence confirmed:

| Seed | NF ΔFID | NF ΔMMD² | NF Δprecision / Δrecall | NF change in median latency | FM ΔFID | FM ΔMMD² | FM Δprecision / Δrecall | FM change in median latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | −0.153 | −0.000836 | +0.107 / −0.048 | −97.150 ms | +4.396 | +0.003040 | +0.030 / −0.132 | +3.430 ms |
| 1 | +0.032 | −0.001675 | +0.108 / −0.101 | −93.882 ms | +10.301 | +0.009297 | +0.017 / −0.125 | +5.248 ms |

All changes are relative to the matched control in the same seed. Anchor NF and control use 60 main NFEs, with one direct inverse for NF. Anchor FM uses 60 main and 60 inverse NFEs, so its latency is not a matched-budget comparison. This cross-check did not regenerate samples, rescore original image arrays, independently rehash unavailable checkpoint bytes, or rerun training. Native reaggregation instructions are in the [reproduction README](../hub-staging/submission/reproduction/README.md#review-the-evidence-or-regenerate-the-historical-report).

## 6. Final evidence and verdict gate

Populate the ledger only from verified manifests and logs. Before synthesizing results, verify candidate SHA/lockfile, run and seed IDs, matching VAE hashes within seed, effective variant settings and parameter counts, valid completion/checkpoint hashes, completed anchor evaluation and example grids for all three variants, complete failure/timeout evidence, and a shared benchmark basis. Keep approved plans, actuals and any projections separate. Explain every deviation: reduced budgets, reconstructed control, release revision and training conflicts, missing original metrics/checkpoints, non-held-out reference, or incomplete seed/metric sweeps.

- **Verified:** requires sufficiently faithful settings and independently reproducible decoded evidence supporting the claim and its cost tradeoffs, with material protocol gaps resolved. A promising independent result is not exact numerical verification.
- **Falsified:** requires a sufficiently faithful, adequately checked comparison and reproducible failure of the central claim; protocol/implementation failure, scaling loss, a mixed metric pattern, a single noisy result, or a timeout do not establish falsification.
- **Inconclusive:** appropriate if only engineering checks ran, essential author settings remain unauthenticated, results are incomplete, or the tested reduced setting does not resolve the claim. Separately state any directional support or disagreement actually observed with configuration and units. The frozen two-seed evidence supports the **inconclusive** verdict for this bounded evaluation. It does not decide the claim under the original Table 1 protocol.

## 7. Hackathon handoff (approval required)

[Official rules](https://huggingface.co/Neurips-2026-MLIntern-Repro) allow Codex and Modal, an honest reduced-scale account, and an inconclusive verdict. The posted closing time is Dec 13, 23:59 Anywhere on Earth (Dec 14, 11:59 UTC / 06:59 Lima). One approved public reproduction Space should contain one-command code, exact environment, reference and measured values, full successful and failed logs after sensitive information is removed, an evidence-backed verdict, and a link to the sanitized trace in a public Hub dataset. A public interactive Explainer is the required build entry selected for this project. It needs the author's own README section and should distinguish paper numbers, engineering-only observations, independently measured metrics, and measured runtime. The user writes the form's personal takeaway. Do not publish artifacts or submit without approval. See [submission checklist](SUBMISSION.md).
