# Preconditioned Flow Matching: Table 1 reproduction protocol

**Scope:** NeurIPS 2026 ML Intern Reproductions, arXiv:2603.02337v5, class-conditional latent MNIST. This is an experiment plan, not a result.

## What the experiment must distinguish

Keeping trainable parameters comparable, does putting capacity into a learned invertible transformation give better decoded samples than putting it into the generator? Does lower distributional discrepancy come at the expense of coverage, or of more work during generation? Compare an enlarged unpreconditioned model with NF and FM preconditioning. Use the small baseline and both ZCA rows only after the three main variants can run and be evaluated.

| Paper reference (not our measurements) | Parameters | FID ↓ | MMD (×10⁻³) ↓ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|
| Enlarged unpreconditioned | 3.37M | 5.42 | 75.46 | 0.5869 | 0.2618 |
| Normalizing-flow preconditioning | 3.37M | 2.74 | 2.95 | 0.7271 | 0.3561 |
| Flow-matching preconditioning | 3.37M | 3.98 | 3.02 | 0.8440 | 0.5486 |

## Controls and provenance

- Pin the upstream code. The [challenge card](https://neurips-2026-mlintern-repro-papers.static.hf.space/index.html#2603.02337) identifies `12b8d7722c01a709447cbc11d893e218b1f31793`; the later documented checkout is `3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6`. The card pin has only project-site assets; the later revision adds MNIST training and sampling. Record both and run the later pinned checkout.
- Train or verify one shared 64-dimensional VAE. Record the data source, official split usage by stage, subset indices (pilot only), and checkpoint hash. Do not call train-plus-test latent training a held-out experiment. Any train-only generator sensitivity analysis is a separate protocol.
- Count active trainable parameters and record component counts. The upstream small baseline is 2,315,585 parameters, not the matched control. The public recipe does not identify the exact enlarged architecture. A reconstructed control should match the totals without unused padding and must be labeled as a reconstruction.
- Record the paper's Appendix I and actual run settings separately. In particular, the released FM generator/preconditioner epoch maxima and NF optimizer/schedule differ from the Appendix I table in the later reference. The run must not silently present these as identical.
- Fix seeds before fitting. Use shared evaluation class counts, initial latent draws where compatible, evaluation counts, decoder, and reference images. Repeat full variants across matched training seeds where resources permit; resampling uncertainty within a run is not training-seed uncertainty.
- Smoke results validate wiring only. Use reduced and explicitly recorded data, iterations, sample counts, and solver steps. Do not compare smoke metrics to Table 1 numerically or use them to claim replication.

## Decoded-image evaluation

Evaluate decoded digits against matching reference images using one frozen extractor and one shared code path across variants. Record extractor identity and weights, preprocessing, split, features, MMD kernel and estimator, nearest-neighbor settings, seeds and sample counts. Report the paper-protocol column only if its feature and metric definitions can actually be reproduced; otherwise report independent values under explicit names, and do not claim direct numerical parity. FID and MMD measure discrepancy; precision and recall distinguish sample fidelity from coverage. Compare seed-level paired changes and distribution of results, not a single favorable seed.

## Cost and quality at comparable inference budgets

Time VAE training, latent encoding, preconditioner fit/training, training-latent transform, and generator training separately. Report one-time shared costs separately from per-variant costs. For inference, record generator, inverse map, decoder, and end-to-end timings with accelerator synchronization, repeated warmup and timed batches, fixed batch size/dtype/solver and one GPU type. Track generator and inverse NFE separately; a direct NF inverse has nonzero latency even without ODE evaluations. Publish latency and images/s together with settings. Compare fixed sampling settings first; then sweep fixed, predeclared step budgets and compare variants at overlapping measured latency, without extrapolating beyond the sweep.

## Verdict rule

- **Verified** only if a faithful matched-capacity run supports the quality/coverage pattern with independently checked decoded samples and accounts for complete inference cost.
- **Falsified** only if an adequately powered, faithful comparison shows the claimed advantage fails under the stated conditions and the result survives implementation checks.
- **Inconclusive** if only the pilot ran, an essential author protocol cannot be recovered, results are unstable/mixed without enough evidence, or the full evidence is unavailable. Distinguish any independently observed directional result from numerical reproducibility.

[Paper v5 and Table 1](https://arxiv.org/html/2603.02337v5#S5.T1) · [Appendix I](https://arxiv.org/html/2603.02337v5#A9.T9) · [Official code](https://github.com/ahxmeds/preconditioned-flow-matching) · [Challenge rules](https://huggingface.co/Neurips-2026-MLIntern-Repro)
