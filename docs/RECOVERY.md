# Interrupted first Modal candidate: recovery conditions

The original seed-0 app stopped while training the shared VAE. Modal reported a cancellation, not a verified cause. The original wrapper, logs, and weights are retained unchanged. No pilot weights are imported.

After confirming the original app stopped with zero tasks, the workspace lease is free, and the GPU budget is approved, issue exactly one detached call from the pinned recovery worktree:

```text
modal run --detach --env main scripts/modal_job.py::candidate --run-id pfm-candidate-20261209-recovery-s0 --seed 0 --recover-original-s0 --authorized
```

The new attempt continues from the last saved VAE epoch only if original model hashes, seed, recipe, MNIST hashes, hardware, optimizer/RNG state, and best validation checkpoint agree. Verification failure stops the run; it never silently restarts training. Confirm the authoritative Modal app state independently of the original wrapper, which could retain a stale running marker after an external interruption. Do not re-dispatch on ambiguous transport. The launcher returns a function-call ID instead of waiting, and the explicit detach option keeps the ephemeral app separate from the local session.

Report the original VAE time, including discarded partial advancement, plus resumed wall time and checkpoint overhead. The training and evaluation recipes are unchanged; exact CUDA bitwise reproducibility across containers is not claimed. The original VAE wall time is subtracted from both total and VAE cutoffs. Periodic commits preserve normally atomic upstream checkpoints; a future recovery must validate the best/last pair. This option restores only the original interrupted VAE; later interruptions are not automatically retried.

Official guides: [detached Modal Apps](https://modal.com/docs/guide/apps), [spawn](https://modal.com/docs/reference/modal.Function#spawn), [durable checkpoints](https://modal.com/docs/examples/long-training).
