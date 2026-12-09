# Private, bounded MNIST candidate (not a Table 1 replication)

This branch starts from private calibration revision `9222c1f92ee73690fd7feb5964786aec93490ab3`; the authors' source remains pinned to `3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6`. No pilot/calibration checkpoint can be reused. This page describes evaluation commands, not authorization to run cloud compute.

## Frozen first comparison

- Matched/no-preconditioner, NF, FM; parameter counts 3,372,427 / 3,374,401 / 3,372,390; reconstructed enlarged baseline architecture.
- All official training and test rows are retained in the authors' latent-training preparation. The VAE fits only train, uses test to select its best validation checkpoint, and is shared. The reference is the official test split, which is therefore not independent of training exposure.
- Nominal planning caps: 20 VAE epochs, 100 main-field epochs each, 5,000 NF updates, 100 FM preconditioner epochs; freeze the approved values before looking at quality. Main fields receive equal data passes, not necessarily equal optimizer steps, FLOPs or wall-clock time. Both shortened schedules and epoch count are deviations. FM forward cache retains the upstream 300 Euler steps. No synthetic or repeated subset.
- Default candidate has 1,000 generated and 1,000 real, each with 100 images per class. Record the generated and reference digests, conditioning and training seeds, and independent Inception-v3 ImageNet pool2048 settings. At n=1,000 the empirical covariance is rank deficient and FID is finite-sample-sensitive: compare within this point, not against paper numbers or estimates at another n. Table 1's metric-definition gaps remain. One training seed has no between-training-seed interval.
- `g7-anchor` uses RK4 15 main steps (60 ODE NFE) for all arms, plus 15 FM inverse steps (60 ODE NFE) and the NF direct inverse where applicable. This is inspired by v5 Appendix G.7/Table 4, not a claim that it was the undisclosed exact Table 1 sampling protocol. Legacy `common` is 150 main RK4 steps (600 main NFE).
- `sweep` separately measures matched **total ODE** budgets 60, 120 and 240. Matched and NF spend all calls on main; FM (main/inverse) steps are (8,7), (15,15), and (30,30). One NF network inverse is required at every NF point and goes in real latency but not ODE NFE. Compare synchronized per-stage time, latency and throughput on the same GPU type/sampling batch, using measured overlapping latency if present; never equate matched NFE with matched seconds. No interpolation across unsupported regions.

## Staged entrypoint

Run from a Linux checkout with pinned dependencies and upstream, pre-approved compute, and a persistent output volume. Reuse the same data path, output path and training flags for all commands. Example values are configuration defaults, not an approved resource reservation.

```bash
RUN=(python scripts/run_experiment.py --profile candidate --device cuda --provider modal --output /repro/RUN --vae-epochs 20 --main-epochs 100 --nf-steps 5000 --fm-pre-epochs 100)
"${RUN[@]}" --phase train --train-stages vae
"${RUN[@]}" --phase train --resume --train-stages matched
"${RUN[@]}" --phase train --resume --train-stages nf-pre
"${RUN[@]}" --phase train --resume --train-stages nf-flow
"${RUN[@]}" --phase train --resume --train-stages fm-pre
"${RUN[@]}" --phase train --resume --train-stages fm-flow
"${RUN[@]}" --phase evaluate --budget g7-anchor --num-samples 1000 --eval-samples 1000 --reference-samples 1000
# Only after examining measured runtime and gaining approval, if applicable:
# "${RUN[@]}" --phase evaluate --budget sweep --num-samples 1000
```

`--phase train` never samples. `--phase sample` and `--phase score` split evaluation; score requires an exact verified sampling artifact for its declared settings. `--phase evaluate` skips intact sample artifacts and scores them or renders a new requested point first. Change `--num-samples` and both metric counts symmetrically without retraining; distinct candidate points remain in `variants.*.point_versions`. For a larger run, cap balanced official test reference at 8,900. Choose other seeds with distinct output folders.

The JSON run manifest is written by rename, includes full-training completion, data/config provenance and every stage attempt. Files are accepted only when current input and output hashes match the relevant completed stage. Train subsets may be combined, always execute in dependency order, and the final comparison will refuse to sample unless all requested train stages verify. Resuming training never shortcuts into an unverified in-progress or failed upstream `last.pt`: preserve the ambiguous stage directory in `quarantine/`, then restart only that stage. Do not run concurrent processes against the same output directory. A prior calibration manifest or pre-v2 run is not an accepted migration source.
