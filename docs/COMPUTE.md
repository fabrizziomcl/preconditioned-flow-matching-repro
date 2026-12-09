# Compute approval worksheet

Sequence: Colab Pro smoke first; Modal after a successful GPU pilot and an approved budget; Hugging Face Jobs only for a documented reason. The completed local CPU check is a preparatory software test, not evidence from Colab.

Before initiating a paid job or one that materially uses credits, supply account/workspace, GPU type/count, actual pilot accelerator and balance, pilot stage timings, per-stage projected duration, estimated compute/storage costs, authorized cap, and stop condition. Never infer GPU-hours from the author's GPU count or use the CPU smoke latency to size a GPU job.

The staged Modal entry point requests one NVIDIA L4, four CPU cores, 16 GiB RAM, one concurrent container and no retries. Modal's public resource rates checked on 9 December 2026 imply approximately $1.058 per active hour for that GPU/CPU/RAM combination, excluding image build, volume, egress, taxes and other charges. This is not a run estimate or authorization. [Modal pricing](https://modal.com/pricing). The wrapper stops subprocess execution at the supplied time limit and reserves time for shutdown; total billed work may include platform overhead. The wrapper was not launched.

After the Colab pilot: collect steady-state per-update times for VAE and all fit stages, measured forward/inverse/decode batch times, and volumes/counts. Multiply by actual planned updates or batches separately, reserve setup/checkpoint/metrics overhead, and select a conservative runtime range. Use the same confirmed device model for all timed Modal variants. Do not represent prior CPU timings as representative of that device.
