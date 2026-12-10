"""Decode class-balanced samples and record synchronized, I/O-free inference."""

from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from preconditioned_flow_matching import mnist
from preconditioned_flow_matching.flow_matching import (
    EVALUATIONS_PER_STEP, FlowMatchingPreconditioner, integrate,
)
from preconditioned_flow_matching.preconditioners import NormalizingFlowPreconditioner
from preconditioned_flow_matching.runtime import fingerprint, load_checkpoint, restore_model


@torch.inference_mode()
def sample(config, runtime, vae_path, count, batch, output, solver, steps,
           inverse_steps, seed, warmups=2, repeats=3):
    cfg = config
    device = runtime.device
    run_dir = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    vae = restore_model(mnist._vae(cfg).to(device), vae_path, cfg, "vae").eval()
    field = mnist._field(cfg, "flow").to(device).eval()
    checkpoint = load_checkpoint(run_dir / "flow/last.pt", cfg, "flow")
    field.load_state_dict(checkpoint["ema"] or checkpoint["model"], strict=True)
    dependencies = {"vae": fingerprint(vae_path), "latent_source": cfg["data"]["latent_source"]}
    kind = cfg["preconditioner"]["type"]
    preconditioner = None
    if kind != "none":
        path = run_dir / "preconditioner" / (
            "best.pt" if kind == "flow_matching" else "last.pt"
        )
        preconditioner = mnist._load_preconditioner(cfg, runtime, kind, path, dependencies)
        dependencies["preconditioner"] = fingerprint(path)
    if any(checkpoint["dependencies"].get(k) != v for k, v in dependencies.items()):
        raise RuntimeError("Sampling checkpoint does not match its recorded dependencies")
    inverse_solver = None
    if isinstance(preconditioner, FlowMatchingPreconditioner):
        preconditioner.inverse_steps = inverse_steps
        inverse_solver = preconditioner.inverse_solver

    def gen(noise, labels):
        return integrate(partial(field, labels=labels), noise, steps, solver)

    def invert(latent, labels):
        if isinstance(preconditioner, NormalizingFlowPreconditioner):
            return preconditioner.inverse(latent, labels)[0]
        if preconditioner is not None:
            return preconditioner.inverse(latent, labels)
        return latent

    def decode(latent):
        return vae.decode(latent).clamp(0, 1)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def measure(fn):
        sync()
        start = perf_counter()
        value = fn()
        sync()
        return value, (perf_counter() - start) * 1e3

    gen_rng = torch.Generator(device=device).manual_seed(seed)
    # Interleaving labels keeps every multiple-of-ten batch balanced.
    labels = torch.arange(count, device=device) % 10
    # Pre-generate random inputs in one tensor so changing batch does not change samples.
    noises = torch.randn(count, vae.latent_dim, generator=gen_rng, device=device)
    ref_noise, ref_labels = noises[:batch], labels[:batch]
    for _ in range(warmups):
        decode(invert(gen(ref_noise, ref_labels), ref_labels))
    full_timings = []
    for _ in range(repeats):
        _, t = measure(lambda: decode(invert(gen(ref_noise, ref_labels), ref_labels)))
        full_timings.append(t)

    stage_rows, arrays = [], []
    for noise, digits in zip(noises.split(batch), labels.split(batch), strict=True):
        latent, tm = measure(lambda: gen(noise, digits))
        if preconditioner is None:
            before, ti = latent, 0.0
        else:
            before, ti = measure(lambda: invert(latent, digits))
        images, td = measure(lambda: decode(before))
        arrays.append(images.cpu().numpy())
        stage_rows.append({"size": len(noise), "main_ms": tm, "inverse_ms": ti, "decode_ms": td})
    arrays = np.concatenate(arrays).astype(np.float32, copy=False)
    np.save(output / "images.npy", arrays, allow_pickle=False)
    np.save(output / "labels.npy", labels.cpu().numpy(), allow_pickle=False)
    pick = [i for row in range(min(8, count // 10)) for i in range(row * 10, row * 10 + 10)]
    if pick:
        pixels = np.uint8(np.rint(arrays[pick].reshape(-1, 10, 28, 28).transpose(0, 2, 1, 3).reshape(-1, 280) * 255))
        Image.fromarray(pixels).resize((560, pixels.shape[0] * 2), Image.Resampling.NEAREST).save(output / "grid.png")
    ref_batch = min(batch, count)
    same_size = [row for row in stage_rows if row["size"] == ref_batch]
    main_nfe = steps * EVALUATIONS_PER_STEP[solver]
    inverse_nfe = inverse_steps * EVALUATIONS_PER_STEP[inverse_solver] if inverse_solver else 0
    timing = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": str(device), "num_samples": count, "batch_size": ref_batch,
        "warmups": warmups, "end_to_end_repeats": repeats,
        "main_solver": solver, "main_steps": steps, "main_nfe": main_nfe,
        "inverse_solver": inverse_solver, "inverse_steps": inverse_steps if inverse_solver else 0,
        "inverse_nfe": inverse_nfe, "total_nfe": main_nfe + inverse_nfe,
        "inverse_kind": kind, "seed": seed,
        "measurement": "medians; synchronized; excludes model load, host transfer, noise creation and file I/O",
        **{key: median(row[key] for row in same_size) for key in ("main_ms", "inverse_ms", "decode_ms")},
        "end_to_end_ms": median(full_timings),
        "end_to_end_ms_raw": full_timings,
        "samples_per_second": ref_batch * 1000 / median(full_timings),
        "batches": stage_rows,
    }
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    return timing
