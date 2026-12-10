# Frozen bounded MNIST comparison

**Completed for both bounded seeds; results are staged separately.** See the [verified report](../evidence/table1/REPORT.md). The author's exact enlarged control and metric definitions are not available. The reconstructed enlarged unpreconditioned control (3,372,427 active parameters) is compared with NF (3,374,401) and FM (3,372,390). Official train and test latents enter generator training; the shared 64-dimensional VAE fits train and selects on official test. The official-test reference is not held out. Independent metrics do not establish numerical parity with Table 1.

| Setting | Frozen value |
| --- | --- |
| Training seeds | 0 and 1, shared VAE per seed; sampling/reference seed 42 for both |
| Training caps | 100 VAE epochs, 250 generator epochs each, 15,000 NF preconditioner optimizer updates, 250 FM preconditioner epochs |
| Primary quality anchor | g7-anchor: 3,000 class-balanced generated and 3,000 class-balanced official-test reference images per arm per seed |
| Anchor inference | Same device and batch 128; 15 RK4 main steps (60 NFE) per arm; FM adds 15 inverse RK4 steps (60 NFE). Direct NF inverse still costs latency. |
| Timing-only sweep | sample phase, 130 generated per arm per point, batch 128, total ODE NFE 60/120/240; **no metric scoring at sweep points** |
| Engineering bounds | One NVIDIA L4 container at a time; 16-hour outer timeout per seed, including a 120 s shutdown reserve; no automatic retries |

At matched sweep totals, FM uses (main, inverse) RK4 steps (8, 7), (15, 15), (30, 30). Matched and NF direct all ODE NFE to the main integration: (15, 0), (30, 0), (60, 0). NF adds its network inverse. The sweep is a timing comparison only. Equal NFE is not equal time. The short schedules, reconstructed baseline, exposed reference split, and G.7-inspired anchor are limitations. FID at 3,000 samples remains finite-sample-sensitive. Compare fixed-n scores within the anchor and report paired per-seed differences, not a strong training-seed interval from two seeds.

Per-stage time limits in minutes: VAE 270, matched 120, NF pre 270, NF flow 120, FM pre 105, FM flow 45, anchor 20, timing 10. The provider outer limit can stop earlier. These are maximums, not predicted durations or a promise of completed training. Do not reuse earlier diagnostic or calibration checkpoints.

## Local CLI equivalent

Only use a separately authorized Linux/CUDA environment. This uses the CLI directly, not a paid provider launcher. Install pinned dependencies/upstream first with `bash env/setup.sh`. Keep each seed's output separate, same config throughout, one process at a time.

~~~bash
for seed in 0 1; do
  RUN=(python scripts/run_experiment.py --profile candidate --device cuda --provider local
       --output "runs/candidate-s$seed" --threads 4 --batch-size 128 --seed "$seed" --sample-seed 42
       --variants matched nf fm --vae-epochs 100 --main-epochs 250 --nf-steps 15000 --fm-pre-epochs 250)
  "${RUN[@]}" --phase train --budget g7-anchor --num-samples 3000 --eval-samples 3000 --reference-samples 3000 --train-stages vae
  for stage in matched nf-pre nf-flow fm-pre fm-flow; do
    "${RUN[@]}" --phase train --resume --budget g7-anchor --num-samples 3000 --eval-samples 3000 --reference-samples 3000 --train-stages "$stage"
  done
  "${RUN[@]}" --phase evaluate --resume --budget g7-anchor --num-samples 3000 --eval-samples 3000 --reference-samples 3000
done
python scripts/metric_summary.py --runs runs/candidate-s0 runs/candidate-s1 --output runs/paired-anchor-summary.json
# Aggregate before timing, since the last timing phase leaves metricless sweep points in manifest.json.
for seed in 0 1; do
  python scripts/run_experiment.py --profile candidate --device cuda --provider local \
    --output "runs/candidate-s$seed" --threads 4 --batch-size 128 --seed "$seed" --sample-seed 42 \
    --variants matched nf fm --vae-epochs 100 --main-epochs 250 --nf-steps 15000 --fm-pre-epochs 250 \
    --phase sample --resume --budget sweep --num-samples 130 --eval-samples 130 --reference-samples 130
done
~~~

The optional Modal launcher is bundled under `scripts/modal_job.py` and enforces the time caps separately; neither Space app invokes it. Never score the 130-image timing sweep. Report primary-anchor quality versus its measured cost separately from the timing-only curve. Mark incomplete runs as incomplete and never fill absent evidence from the paper or pilot.
