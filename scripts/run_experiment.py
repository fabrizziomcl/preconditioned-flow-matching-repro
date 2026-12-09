#!/usr/bin/env python
"""Pinned Table 1 pipeline. No service login, publication, or remote job launch."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "matched": "no_preconditioner", "nf": "nf_preconditioner",
    "fm": "fm_preconditioner", "small": "no_preconditioner",
}


def args_from_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("smoke", "calibration", "full"), default="smoke")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--upstream", type=Path, default=Path(os.getenv("PFM_UPSTREAM", str(ROOT / ".upstream"))))
    p.add_argument("--device", default="auto")
    p.add_argument("--provider", default="local")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--eval-samples", type=int, help="Generated independent-metric sample count; default min(generated, 8900)")
    p.add_argument("--reference-samples", type=int, help="Independent-metric reference count; default min(generated, 8900)")
    p.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=["matched", "nf", "fm"])
    p.add_argument("--budget", choices=("common", "matched-nfe", "native", "all"), default="common")
    p.add_argument("--resume", action="store_true", help="Skip verified completed stages and resume compatible upstream last.pt checkpoints.")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.seed < 0 or a.sample_seed < 0 or a.threads < 1:
        p.error("non-negative seeds and positive thread count required")
    if len(set(a.variants)) != len(a.variants):
        p.error("variants must be distinct")
    return a


def checked_git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    a = args_from_cli()
    import yaml

    profiles = yaml.safe_load((ROOT / "configs/profiles.yaml").read_text())
    expected = profiles["upstream_revision"]
    revision = checked_git(a.upstream, "rev-parse", "HEAD")
    if revision != expected or checked_git(a.upstream, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"Expected clean upstream revision {expected}, got {revision}")
    sys.path.insert(0, str((a.upstream / "src").resolve()))
    import torch
    from torch import nn
    from torch.utils.data import Subset
    from preconditioned_flow_matching import mnist
    from preconditioned_flow_matching.config import load_config
    from preconditioned_flow_matching.preconditioners import NormalizingFlowPreconditioner
    from preconditioned_flow_matching.runtime import Runtime
    from time_sampling import sample

    torch.set_num_threads(a.threads)
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not a.resume:
        raise RuntimeError("Existing run; use a new output or pass --resume")
    signature = {
        k: v for k, v in vars(a).items()
        if k not in {"resume", "output", "upstream", "data_dir"}
    }
    profile = profiles["profiles"][a.profile]
    samples = a.num_samples if a.num_samples is not None else profile["num_samples"]
    batch = a.batch_size if a.batch_size is not None else profile["batch_size"]
    if samples < 10 or samples % 10 or batch < 1:
        raise ValueError("Use balanced sample counts (multiple of 10) and a positive batch size")
    eval_count = a.eval_samples if a.eval_samples is not None else min(samples, 8900)
    ref_count = a.reference_samples if a.reference_samples is not None else min(samples, 8900)
    if not 10 <= eval_count <= samples or eval_count % 10 or not 10 <= ref_count <= 8900 or ref_count % 10:
        raise ValueError("Evaluation counts must be balanced multiples of 10, bounded by available samples")
    smoke = a.profile == "smoke"
    calibration = a.profile == "calibration"
    if calibration and (a.resume or a.num_samples is not None or a.batch_size is not None or a.budget != "common"):
        raise ValueError("Calibration requires fresh output and the fixed cap, sample and batch settings")
    calibrator = None
    if calibration:
        from preconditioned_flow_matching import runtime as runtime_module
        from calibration import Calibration
        calibrator = Calibration(torch, mnist, runtime_module, profile)
        calibrator.install()
    manifest = {
        "status": "running", "profile": a.profile, "upstream": revision, "provider": a.provider,
        "signature": signature, "runs": [], "variants": {},
        "evidence_use": "engineering_only" if (smoke or calibration) else "candidate_not_verdict",
        "sources": {
            "paper": "https://arxiv.org/abs/2603.02337v5",
            "card": "https://neurips-2026-mlintern-repro-papers.static.hf.space/data/p/2603.02337.json",
            "card_commit": "12b8d7722c01a709447cbc11d893e218b1f31793",
            "code_commit": revision,
            "deviation": "Card revision predates the released MNIST training code.",
        },
        "sample_counts": {"generated": samples, "independent_generated": 0 if calibration else eval_count, "independent_reference": 0 if calibration else ref_count},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch_num_threads": torch.get_num_threads(),
        },
        "warnings": [
            "Exact matched enlarged architecture not released. Reconstructed with base width 311, final hidden width 84; not dormant padding.",
            "Training retains pinned upstream hyperparameters, including FM recipe epoch-count differences from v5 Appendix I.",
            "VAE fits train and selects on official test; upstream latent training uses train+test. Official test reference is not held out for these candidates.",
            "Default common sampler harmonizes solver and main budget; native and matched-total-NFE points are separately labeled.",
            "NF inverse's coupling-network evaluations are not ODE NFE; its latency remains in total.",
            "Independent scores are not authentication of unknown Table 1 metric definitions.",
            "Profile full runs one seed and pinned upstream training in one process, not the authors’ unspecified per-run DDP setup.",
        ] + ([
            "NON-EVIDENCE: calibration uses real architectures and pinned training batch sizes but capped optimizer updates, capped validation and one FM cache batch. No independent quality scores are computed.",
            "FM generator calibration repeats the single encoded batch. Never resume from these checkpoints or report extrapolated quality. Model+optimizer projections exclude startup, data I/O, EMA, validation, evaluation and checkpoint costs.",
            "Inference calibration caps both ODE solves to 12 RK4 steps; timings are for that budget only."
        ] if calibration else []) + (["NON-EVIDENCE: reduced smoke with deterministic stratified subsets, one train epoch/tiny VAE, omitted perceptual loss and tiny sampler; never compare its scores to Table 1."] if smoke else []),
    }
    if manifest_path.exists():
        before = json.loads(manifest_path.read_text())
        if before["signature"] != signature or before["upstream"] != revision:
            raise RuntimeError("Resume requires identical run settings and revision")
        manifest["runs"] = before["runs"]
    (out / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    write_json(manifest_path, manifest)

    original_field = mnist._field
    def field(config, stage):
        model = original_field(config, stage)
        adjusted = config["training"].get("repro_final_width")
        if stage == "flow" and adjusted:
            old = model.conv[10]
            model.conv[10] = nn.Conv2d(old.in_channels, adjusted, 3, padding=1)
            model.conv[12] = nn.Conv2d(adjusted, 1, 1)
        return model
    mnist._field = field

    if smoke:
        original_datasets = mnist._datasets
        def subset_datasets(config, *, download):
            datasets = original_datasets(config, download=download)
            select = (profile["train_per_class"], profile["test_per_class"])
            return tuple(
                Subset(dataset, torch.cat([
                    torch.where(dataset.targets == digit)[0][:k] for digit in range(10)
                ]).tolist())
                for dataset, k in zip(datasets, select, strict=True)
            )
        mnist._datasets = subset_datasets

    data_dir = a.data_dir.resolve()
    configs = {}
    for tag in dict.fromkeys(["small", *a.variants]):
        config = load_config(a.upstream / f"configs/mnist/{VARIANTS[tag]}.yaml", [])
        config.update(seed=a.seed, device=a.device, output_dir=str(out / tag), data_dir=str(data_dir))
        if tag == "matched":
            config["training"].update(width=311, repro_final_width=84)
        if smoke:
            config["vae"].update(base_channels=8, residual_blocks=1, epochs=1,
                                 batch_size=10, workers=0, perceptual_weight=0.0,
                                 save_every=1)
            config["training"].update(epochs=1, batch_size=10, workers=0,
                                      save_every=1, save_at=[1])
            if tag in {"nf", "fm"}:
                cfg = config["preconditioner"]
                cfg.update(batch_size=10, workers=0, save_every=1)
                if tag == "nf":
                    cfg["steps"] = profile["nf_steps"]
                else:
                    cfg.update(epochs=profile["epochs"], encode_steps=2,
                               decode_steps=2, encoding_batch_size=10)
        configs[tag] = config
        d = out / tag
        d.mkdir(exist_ok=True)
        (d / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    original_latents = mnist._latents
    original_transform = mnist._transformed_latents
    original_nf_forward = NormalizingFlowPreconditioner.forward
    active = None
    pending = []
    components = {}
    def wrap(name, func):
        def timed(*args, **kwargs):
            if active is None:
                return func(*args, **kwargs)
            if active.type == "cuda":
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                try:
                    return func(*args, **kwargs)
                finally:
                    e.record()
                    pending.append((name, s, e))
            started = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                components[name] = components.get(name, 0.0) + time.perf_counter() - started
        return timed
    mnist._latents = wrap("vae_latent_encoding", original_latents)
    mnist._transformed_latents = wrap("fm_latent_cache_inclusive", original_transform)
    NormalizingFlowPreconditioner.forward = wrap("nf_forward_transform", original_nf_forward)

    @contextmanager
    def stage(name, runtime, checkpoint=None, inputs=()):
        nonlocal active
        existing = next((row for row in reversed(manifest["runs"]) if row["stage"] == name and row["status"] == "complete"), None)
        inputs_sha256 = {str(p.relative_to(out)): digest(p) for p in inputs}
        if (a.resume and checkpoint and existing and checkpoint.exists()
            and existing.get("sha256") == digest(checkpoint)
            and existing.get("inputs_sha256") == inputs_sha256):
            yield False
            return
        run_log = out / "logs"
        run_log.mkdir(exist_ok=True)
        path = run_log / f"{len(manifest['runs']):03d}_{name}.log"
        row = {"stage": name, "status": "running", "inputs_sha256": inputs_sha256, "log": str(path.relative_to(out))}
        manifest["runs"].append(row)
        write_json(manifest_path, manifest)
        previous_stdout, previous_stderr = sys.stdout, sys.stderr
        with path.open("w") as file:
            sys.stdout, sys.stderr = Tee(previous_stdout, file), Tee(previous_stderr, file)
            handler = logging.StreamHandler(sys.stderr)
            logging.getLogger().addHandler(handler)
            logging.getLogger().setLevel(logging.INFO)
            started = time.perf_counter()
            active = runtime.device
            pending.clear()
            components.clear()
            if calibrator is not None:
                calibrator.begin(row, runtime.device)
            try:
                print(f"START {name}: {runtime.device}", flush=True)
                yield True
                if checkpoint:
                    row["sha256"] = digest(checkpoint)
                    row["artifact"] = str(checkpoint.relative_to(out))
                row["status"] = "complete"
            except BaseException as exc:
                row["status"] = "failed"
                if calibration:
                    row["error_type"] = type(exc).__name__
                    row["cuda_oom"] = isinstance(exc, torch.OutOfMemoryError)
                traceback.print_exc()
                raise
            finally:
                if active.type == "cuda":
                    torch.cuda.synchronize(active)
                    for component, s, e in pending:
                        components[component] = components.get(component, 0.0) + s.elapsed_time(e) / 1000
                if calibrator is not None:
                    calibrator.finish(row)
                row["wall_seconds"] = time.perf_counter() - started
                row["component_seconds_nonadditive"] = dict(components)
                if calibration and name == "fm_flow" and "fm_latent_cache_inclusive" in components and row["status"] == "complete":
                    cache = row["capped_nontraining_loads"][0]
                    measured = components["fm_latent_cache_inclusive"]
                    row["fm_full_cache_projection"] = {
                        "measured_seconds": measured,
                        "measured_batches": cache["cap"],
                        "pinned_full_batches": cache["available_batches"],
                        "projected_seconds": measured * cache["available_batches"] / cache["cap"],
                        "caveat": "Single batch (with cold start) times full batch count; independent of the optimizer time.",
                    }
                print(f"END {name}: {row['status']} ({row['wall_seconds']:.3f}s)", flush=True)
                active = None
                logging.getLogger().removeHandler(handler)
                sys.stdout, sys.stderr = previous_stdout, previous_stderr
                write_json(manifest_path, manifest)

    shared = dict(configs["small"], output_dir=str(out / "shared"))
    vae_path = out / "shared" / "vae" / "best.pt"

    def train(config, runtime, step, checkpoint, inputs=()):
        with stage(f"{Path(config['output_dir']).name}_{step}", runtime, checkpoint, inputs) as run:
            if run:
                last = checkpoint.parent / "last.pt"
                prior = [entry for entry in manifest["runs"][:-1] if entry["stage"] == f"{Path(config['output_dir']).name}_{step}"]
                previous = prior[-1] if prior else None
                may_resume = (
                    a.resume and last.exists() and previous
                    and previous.get("status") in {"running", "failed"}
                    and previous.get("inputs_sha256") == manifest["runs"][-1].get("inputs_sha256")
                )
                mnist.train(config, runtime, SimpleNamespace(
                    stage=step, resume=last if may_resume else None, vae_checkpoint=None if step == "vae" else vae_path,
                    preconditioner_checkpoint=None,
                ))

    def point(tag, config, budget):
        if smoke or calibration:
            return "rk4", profile["solver_steps"], profile["solver_steps"]
        sampler = profiles["inference"]
        if budget == "native":
            return config["sampling"]["solver"], config["sampling"]["steps"], config["preconditioner"].get("decode_steps", 0)
        if budget == "matched-nfe":
            steps, inverse = sampler["shared_total_nfe"].get(tag, sampler["shared_total_nfe"]["matched"])
            return sampler["main_solver"], steps, inverse
        return sampler["main_solver"], sampler["main_steps"], sampler["fm_inverse_steps"]

    try:
        with Runtime(shared, distributed=False) as runtime:
            if torch.cuda.is_available() and runtime.device.type == "cuda":
                manifest["environment"]["gpu"] = torch.cuda.get_device_name(runtime.device)
            with stage("prepare_mnist", runtime) as run:
                if run:
                    mnist.prepare(shared, runtime, SimpleNamespace())
                    manifest["mnist_files"] = {
                        p.name: digest(p) for p in sorted((data_dir / "MNIST/raw").glob("*-ubyte"))
                    }
            train(shared, runtime, "vae", vae_path)
        for tag in a.variants:
            cfg = configs[tag]
            with Runtime(cfg, distributed=False) as runtime:
                kind = cfg["preconditioner"]["type"]
                stages = {"flow": sum(p.numel() for p in mnist._field(cfg, "flow").parameters())}
                if kind == "normalizing_flow":
                    stages["preconditioner"] = sum(p.numel() for p in mnist._normalizing_flow(cfg).parameters())
                if kind == "flow_matching":
                    stages["preconditioner"] = sum(p.numel() for p in mnist._field(cfg, "preconditioner").parameters())
                total = sum(stages.values())
                if tag in profiles["parameter_targets"] and total != profiles["parameter_targets"][tag]:
                    raise RuntimeError(f"{tag}: parameter count drift: {total}; expected {profiles['parameter_targets'][tag]}")
                manifest["variants"][tag] = {"parameters": total, "parameters_by_stage": stages, "points": {}}
                write_json(manifest_path, manifest)
                vdir = out / tag
                if kind != "none":
                    pc = "best.pt" if kind == "flow_matching" else "last.pt"
                    path = vdir / "preconditioner" / pc
                    train(cfg, runtime, "preconditioner", path, (vae_path,))
                    inputs = (vae_path, path)
                else:
                    inputs = (vae_path,)
                train(cfg, runtime, "flow", vdir / "flow" / "last.pt", inputs)
                budgets = ("common", "matched-nfe", "native") if a.budget == "all" and not smoke else (a.budget if a.budget != "all" else "common",)
                for budget in budgets:
                    solver, steps, inverse = point(tag, cfg, budget)
                    point_dir = vdir / ("samples" if budget == budgets[0] else f"samples_{budget}")
                    with stage(f"{tag}_{budget}_sampling", runtime) as run:
                        if run:
                            timing = sample(cfg, runtime, vae_path, samples, batch, point_dir,
                                            solver, steps, inverse, a.sample_seed,
                                            warmups=1 if smoke else 2, repeats=2 if smoke else 5)
                    if calibration:
                        manifest["variants"][tag]["points"][budget] = {
                            "timing": str((point_dir / "timing.json").relative_to(out)),
                            "total_nfe": timing["total_nfe"],
                            "evidence_use": "engineering_only",
                        }
                        write_json(manifest_path, manifest)
                        continue
                    metrics = point_dir / "metrics.json"
                    with stage(f"{tag}_{budget}_evaluation", runtime, metrics, (point_dir / "images.npy", point_dir / "labels.npy")) as run:
                        if run:
                            command = [
                                sys.executable, "-u", str(ROOT / "scripts/evaluate.py"),
                                "--images", str(point_dir / "images.npy"),
                                "--labels", str(point_dir / "labels.npy"),
                                "--data-dir", str(data_dir), "--output", str(metrics),
                                "--device", str(runtime.device), "--samples", str(eval_count),
                                "--reference-samples", str(ref_count),
                                "--seed", str(a.sample_seed),
                            ] + (["--smoke"] if smoke else [])
                            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                            assert child.stdout is not None
                            for line in child.stdout:
                                print(line, end="", flush=True)
                            if child.wait():
                                raise RuntimeError(f"Metric script exit code {child.returncode}")
                    manifest["variants"][tag]["points"][budget] = {
                        "timing": str((point_dir / "timing.json").relative_to(out)),
                        "metrics": str(metrics.relative_to(out)),
                        "grid": str((point_dir / "grid.png").relative_to(out)),
                        "total_nfe": timing["total_nfe"],
                    }
                    write_json(manifest_path, manifest)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
