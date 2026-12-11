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
    p.add_argument("--profile", choices=("smoke", "calibration", "candidate", "full"), default="smoke")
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
    p.add_argument("--phase", choices=("all", "train", "sample", "evaluate", "score"), default="all",
                   help="evaluate renders and scores verified checkpoints; score uses verified rendered images")
    p.add_argument("--train-stages", nargs="+",
                   choices=("vae", "matched", "nf-pre", "nf-flow", "fm-pre", "fm-flow", "small"),
                   help="train phase only: ordered-by-dependency subset, preserving completed verified outputs")
    p.add_argument("--budget", choices=("common", "g7-anchor", "matched-nfe", "sweep", "native", "all"),
                   help="default g7-anchor for candidate, common otherwise")
    for field in ("vae-epochs", "main-epochs", "nf-steps", "fm-pre-epochs"):
        p.add_argument("--" + field, type=int, help="positive candidate training cap; immutable within an output run")
    p.add_argument("--resume", action="store_true", help="Skip only completed and hash-verified stages; never use ambiguous last.pt.")
    p.add_argument("--recover-original-s0", action="store_true",
                   help="Recover solely from the authorized original Modal seed-0 VAE into a new run")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.seed < 0 or a.sample_seed < 0 or a.threads < 1:
        p.error("non-negative seeds and positive thread count required")
    if len(set(a.variants)) != len(a.variants):
        p.error("variants must be distinct")
    if a.train_stages:
        allowed = {"vae"}
        for name in a.variants:
            allowed.update({f"{name}-pre", f"{name}-flow"} if name in {"nf", "fm"} else {name})
        if (a.phase != "train" or len(set(a.train_stages)) != len(a.train_stages)
                or not set(a.train_stages).issubset(allowed)):
            p.error("--train-stages requires train phase, distinct names and variants in --variants")
    a.budget = a.budget or ("g7-anchor" if a.profile == "candidate" else "common")
    if a.recover_original_s0 and not (
        a.profile == "candidate" and a.phase == "train" and a.train_stages == ["vae"]
        and a.provider == "modal" and a.device == "cuda" and a.seed == 0 and not a.resume
    ):
        p.error("Recovery requires first-stage-only CUDA Modal candidate seed 0 and a fresh output")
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



def budget_points(budget, smoke, profile, inference):
    if smoke:
        return ("common",)  # explicit CLI validation rejects any other smoke budget
    sweep = tuple(f"total-nfe-{4 * steps}" for steps in inference["sweep_total_rk4_steps"])
    if budget == "sweep":
        return sweep
    if budget == "all":
        return ("g7-anchor", *sweep, "common", "native")
    return (budget,)


def point_settings(tag, config, budget, profile, inference):
    kind = config["preconditioner"]["type"]
    uses_ode_inverse = kind == "flow_matching"
    if "solver_steps" in profile:
        steps = profile["solver_steps"]
        return "rk4", steps, steps if uses_ode_inverse else 0
    if budget == "native":
        return (config["sampling"]["solver"], config["sampling"]["steps"],
                config["preconditioner"].get("decode_steps", 0) if uses_ode_inverse else 0)
    if budget == "g7-anchor":
        return ("rk4", inference["g7_main_steps"],
                inference["g7_fm_inverse_steps"] if uses_ode_inverse else 0)
    if budget == "matched-nfe":
        main, inverse = inference["shared_total_nfe"].get(tag, inference["shared_total_nfe"]["matched"])
        return "rk4", main, inverse
    if budget.startswith("total-nfe-"):
        total_nfe = int(budget.rsplit("-", 1)[1])
        total = total_nfe // 4
        if total_nfe % 4 or total not in inference["sweep_total_rk4_steps"]:
            raise ValueError(f"Unknown matched NFE point: {budget}")
        inverse = total // 2 if uses_ode_inverse else 0
        return "rk4", total - inverse, inverse
    return inference["main_solver"], inference["main_steps"], (
        inference["fm_inverse_steps"] if uses_ode_inverse else 0)


def relative_hashes(out, files):
    return {str(p.relative_to(out)): digest(p) for p in files}


def stage_source_hash(name):
    if name.endswith("_sampling"):
        return digest(ROOT / "scripts/time_sampling.py")
    if name.endswith("_evaluation"):
        return digest(ROOT / "scripts/evaluate.py")
    return None


def verified_stage(out, rows, name, artifact, inputs=(), outputs=()):
    """An artifact alone does not constitute completion, even a final last.pt."""
    try:
        expected = relative_hashes(out, inputs)
        source_hash = stage_source_hash(name)
        effects = relative_hashes(out, (artifact, *outputs))
    except (OSError, ValueError):
        return None
    for row in reversed(rows):
        if row.get("stage") != name:
            continue
        # Unsuccessful later runs with the same inputs invalidate this generation.
        if row.get("inputs_sha256") != expected or row.get("stage_source_sha256") != source_hash:
            continue
        if row.get("status") == "complete" and row.get("output_sha256") == effects:
            return row
        return None
    return None


def mnist_hashes(data_dir):
    names = ("train-images", "train-labels", "t10k-images", "t10k-labels")
    root = data_dir / "MNIST/raw"
    files = [next(iter(root.glob(f"{name}-*-ubyte")), None) for name in names]
    if any(f is None for f in files):
        raise RuntimeError("missing required raw MNIST split files")
    return {p.name: digest(p) for p in files}


def candidate_caps(args, profile):
    caps = {}
    for field in ("vae_epochs", "main_epochs", "nf_steps", "fm_pre_epochs"):
        value = getattr(args, field)
        if value is not None and (args.profile != "candidate" or value <= 0):
            raise ValueError(f"--{field.replace('_', '-')} is a positive candidate-profile cap")
        if args.profile == "candidate":
            caps[field] = value if value is not None else profile[field]
    return caps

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
    if a.recover_original_s0 and manifest_path.exists():
        raise RuntimeError("Recover into a fresh output; do not overwrite an existing candidate")
    if a.phase == "score" and not manifest_path.exists():
        raise RuntimeError("Score phase requires a completed sampling manifest")
    if manifest_path.exists() and not (a.resume or a.phase in {"sample", "evaluate", "score"}):
        raise RuntimeError("Existing run; use a new output or pass --resume")
    if a.phase in {"sample", "evaluate"} and not manifest_path.exists():
        raise RuntimeError("Evaluation/sampling phase requires a completed training manifest")
    signature = {
        k: v for k, v in vars(a).items()
        if k not in {"resume", "recover_original_s0", "output", "upstream", "data_dir"}
    }
    profile = profiles["profiles"][a.profile]
    caps = candidate_caps(a, profile)
    training_signature = {
        "plan_version": 2, "profile": a.profile, "seed": a.seed, "variants": sorted(a.variants),
        "training_caps": caps, "upstream": revision,
        "training_source_sha256": digest(Path(__file__)),
        "profile_sha256": digest(ROOT / "configs/profiles.yaml"),
    }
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
    if smoke and a.budget != "common":
        raise ValueError("Smoke implements only the reduced engineering sampler")
    if calibration and (a.resume or a.phase != "all" or a.num_samples is not None or a.batch_size is not None or a.budget != "common"):
        raise ValueError("Calibration requires fresh output and the fixed cap, sample and batch settings")
    calibrator = None
    if calibration:
        from preconditioned_flow_matching import runtime as runtime_module
        from calibration import Calibration
        calibrator = Calibration(torch, mnist, runtime_module, profile)
        calibrator.install()
    manifest = {
        "status": "running", "profile": a.profile, "upstream": revision, "provider": a.provider,
        "signature": signature, "training_signature": training_signature,
        "runs": [], "variants": {}, "phase": a.phase,
        "phase_history": [], "training_caps": caps,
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
            "g7-anchor is Appendix G.7-inspired (60 main NFE and 60 FM inverse NFE), NOT a known exact Table 1 solver setting. Legacy common has 600 main NFE, not 60.",
            "Matched-total-NFE points share ODE evaluation count, not seconds; report actual measured milliseconds and throughput. NF direct inverse is not an ODE NFE.",
            "At candidate default n=1000 and 2048 Inception features, the empirical FID covariance is rank deficient; candidate scores are sample-size-dependent.",
            "NF inverse's coupling-network evaluations are not ODE NFE; its latency remains in total.",
            "Independent scores are not authentication of unknown Table 1 metric definitions.",
            "Profile full runs one seed and pinned upstream training in one process, not the authors’ unspecified per-run DDP setup.",
        ] + ([
            "NON-EVIDENCE: calibration uses real architectures and pinned training batch sizes but capped optimizer updates, capped validation and one FM cache batch. No independent quality scores are computed.",
            "FM generator calibration repeats the single encoded batch. Never resume from these checkpoints or report extrapolated quality. Model+optimizer projections exclude startup, data I/O, EMA, validation, evaluation and checkpoint costs.",
            "Inference calibration caps both ODE solves to 12 RK4 steps; timings are for that budget only."
        ] if calibration else []) + ([
            "CANDIDATE: all official MNIST latent rows and model capacities are retained; training caps and cosine schedule lengths are reduced and declared. Main epoch caps equalize data passes, not updates/FLOPs. Default sample/independent metric count is 1,000 per side; this is not Table 1 parity.",
        ] if a.profile == "candidate" else []) + (["NON-EVIDENCE: reduced smoke with deterministic stratified subsets, one train epoch/tiny VAE, omitted perceptual loss and tiny sampler; never compare its scores to Table 1."] if smoke else []),
    }
    if manifest_path.exists():
        before = json.loads(manifest_path.read_text())
        if before.get("training_signature") != training_signature or before.get("upstream") != revision:
            raise RuntimeError("Resume/evaluation requires matching verified training profile, seed, variants and source")
        manifest["runs"] = before["runs"]
        manifest["variants"] = before["variants"]
        manifest["mnist_files"] = before.get("mnist_files", {})
        manifest["phase_history"] = before.get("phase_history", [])
        manifest["training_complete"] = before.get("training_complete", False)
        if "recovery_lineage" in before:
            manifest["recovery_lineage"] = before["recovery_lineage"]
        if before.get("training_environment"):
            manifest["training_environment"] = before["training_environment"]
    manifest["phase_history"].append({
        "phase": a.phase, "provider": a.provider, "signature": signature, "status": "started",
    })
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
        if caps:
            config["vae"].update(epochs=caps["vae_epochs"], save_every=min(10, caps["vae_epochs"]))
            config["training"].update(epochs=caps["main_epochs"],
                                      save_every=min(10, caps["main_epochs"]), save_at=[caps["main_epochs"]])
            if tag == "nf":
                config["preconditioner"]["steps"] = caps["nf_steps"]
            if tag == "fm":
                config["preconditioner"].update(epochs=caps["fm_pre_epochs"],
                                                save_every=min(10, caps["fm_pre_epochs"]))
        configs[tag] = config
        d = out / tag
        d.mkdir(exist_ok=True)
        config_file = d / "resolved_config.yaml"
        encoded = yaml.safe_dump(config, sort_keys=False)
        if config_file.exists() and config_file.read_text() != encoded:
            raise RuntimeError(f"Resolved configuration changed for {tag}; use identical runtime settings")
        config_file.write_text(encoded)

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
    def stage(name, runtime, checkpoint=None, inputs=(), outputs=(), *, can_reuse=False):
        nonlocal active
        if can_reuse and checkpoint and verified_stage(out, manifest["runs"], name, checkpoint, inputs, outputs):
            yield False
            return
        inputs_sha256 = relative_hashes(out, inputs)
        run_log = out / "logs"
        run_log.mkdir(exist_ok=True)
        path = run_log / f"{len(manifest['runs']):03d}_{name}.log"
        row = {"stage": name, "status": "running", "inputs_sha256": inputs_sha256, "log": str(path.relative_to(out))}
        source_hash = stage_source_hash(name)
        if source_hash is not None:
            row["stage_source_sha256"] = source_hash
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
                    row["output_sha256"] = relative_hashes(out, (checkpoint, *outputs))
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

    use_training = a.phase in {"all", "train"}
    use_sampling = a.phase in {"all", "sample", "evaluate"}
    use_scoring = a.phase in {"all", "evaluate", "score"}
    budgets = budget_points(a.budget, smoke or calibration, profile, profiles["inference"])

    def checkpoint_plan(tag):
        checkpoint = out / tag / "flow" / "last.pt"
        kind = configs[tag]["preconditioner"]["type"]
        if kind == "none":
            return checkpoint, None
        basename = "best.pt" if kind == "flow_matching" else "last.pt"
        return checkpoint, out / tag / "preconditioner" / basename

    def checked_checkpoint(name, artifact, inputs=()):
        return verified_stage(out, manifest["runs"], name, artifact, inputs)

    def require_checkpoint(name, artifact, inputs=()):
        row = checked_checkpoint(name, artifact, inputs)
        if row is None:
            raise RuntimeError(f"Missing or unverified completed artifact for {name}; "
                               "do not use calibration or ambiguous last.pt files")
        return row

    def train(config, runtime, step, checkpoint, inputs=()):
        name = f"{Path(config['output_dir']).name}_{step}"
        with stage(name, runtime, checkpoint, inputs, can_reuse=a.resume) as run:
            if not run:
                return
            resume_path = None
            if a.recover_original_s0 and name == "shared_vae":
                from recover_vae import ORIGINAL_RUN, restore_before_vae
                manifest["recovery_lineage"] = restore_before_vae(
                    out, out.parent / ORIGINAL_RUN, manifest, config, torch)
                manifest["runs"][-1]["recovery_lineage"] = manifest["recovery_lineage"]
                write_json(manifest_path, manifest)
                resume_path = checkpoint.parent / "last.pt"
                print(f"RECOVERY: resuming VAE after epoch {manifest['recovery_lineage']['from_epoch']}", flush=True)
            elif checkpoint.parent.exists():
                # Never pass an ambiguous last.pt to upstream. Preserve failed artifacts.
                quarantine = out / "quarantine" / f"{name}-{len(manifest['runs']):04d}"
                quarantine.parent.mkdir(exist_ok=True)
                checkpoint.parent.rename(quarantine)
                manifest["runs"][-1]["quarantine"] = str(quarantine.relative_to(out))
                write_json(manifest_path, manifest)
            mnist.train(config, runtime, SimpleNamespace(
                stage=step, resume=resume_path, vae_checkpoint=None if step == "vae" else vae_path,
                preconditioner_checkpoint=None,
            ))

    def score(point_dir, dest, runtime):
        command = [
            sys.executable, "-u", str(ROOT / "scripts/evaluate.py"),
            "--images", str(point_dir / "images.npy"),
            "--labels", str(point_dir / "labels.npy"),
            "--data-dir", str(data_dir), "--output", str(dest),
            "--device", str(runtime.device), "--samples", str(eval_count),
            "--reference-samples", str(ref_count), "--seed", str(a.sample_seed),
        ] + (["--smoke"] if smoke else [])
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            assert child.stdout is not None
            for line in child.stdout:
                print(line, end="", flush=True)
            if child.wait():
                raise RuntimeError(f"Metric script exit code {child.returncode}")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

    selected = set(a.train_stages) if a.train_stages else None

    def selected_for(name):
        return use_training and (selected is None or name in selected)

    try:
        with Runtime(shared, distributed=False) as runtime:
            if torch.cuda.is_available() and runtime.device.type == "cuda":
                manifest["environment"]["gpu"] = torch.cuda.get_device_name(runtime.device)
            if use_training:
                with stage("prepare_mnist", runtime):
                    mnist.prepare(shared, runtime, SimpleNamespace())
            observed = mnist_hashes(data_dir)
            if manifest.get("mnist_files") and manifest["mnist_files"] != observed:
                raise RuntimeError("MNIST data files differ from verified training provenance")
            if not use_training and not (manifest.get("mnist_files") and manifest.get("training_complete")):
                raise RuntimeError("Training must complete for all requested variants first")
            manifest["mnist_files"] = observed
            if use_training:
                event_environment = dict(manifest["environment"], provider=a.provider)
                if manifest.get("training_environment", event_environment) != event_environment:
                    raise RuntimeError("All training chunks must keep the same provider, device and environment")
                manifest["training_environment"] = event_environment
            if selected_for("vae"):
                train(shared, runtime, "vae", vae_path)
            require_checkpoint("shared_vae", vae_path)

        # All selected checkpoints must complete and verify before any expensive sample collection.
        training_complete = True
        for tag in a.variants:
            cfg = configs[tag]
            kind = cfg["preconditioner"]["type"]
            with Runtime(cfg, distributed=False) as runtime:
                stages = {"flow": sum(p.numel() for p in mnist._field(cfg, "flow").parameters())}
                if kind == "normalizing_flow":
                    stages["preconditioner"] = sum(p.numel() for p in mnist._normalizing_flow(cfg).parameters())
                if kind == "flow_matching":
                    stages["preconditioner"] = sum(p.numel() for p in mnist._field(cfg, "preconditioner").parameters())
                total = sum(stages.values())
                if tag in profiles["parameter_targets"] and total != profiles["parameter_targets"][tag]:
                    raise RuntimeError(f"{tag}: parameter count drift: {total}; expected {profiles['parameter_targets'][tag]}")
                record = manifest["variants"].setdefault(tag, {"points": {}, "point_versions": {}})
                record.update(parameters=total, parameters_by_stage=stages)
                flow, prec = checkpoint_plan(tag)
                deps = (vae_path, prec) if prec else (vae_path,)
                do_flow = selected_for(f"{tag}-flow" if prec else tag)
                pre_complete = True
                if prec:
                    if selected_for(f"{tag}-pre"):
                        train(cfg, runtime, "preconditioner", prec, (vae_path,))
                    pre_complete = checked_checkpoint(f"{tag}_preconditioner", prec, (vae_path,)) is not None
                    if not pre_complete and (do_flow or selected is None):
                        require_checkpoint(f"{tag}_preconditioner", prec, (vae_path,))
                if do_flow:
                    train(cfg, runtime, "flow", flow, deps)
                flow_complete = pre_complete and checked_checkpoint(f"{tag}_flow", flow, deps) is not None
                if not flow_complete and selected is None:
                    require_checkpoint(f"{tag}_flow", flow, deps)
                training_complete = training_complete and flow_complete
                record["training_complete"] = flow_complete
                write_json(manifest_path, manifest)
        manifest["training_complete"] = training_complete
        write_json(manifest_path, manifest)

        if use_sampling or use_scoring:
            for tag in a.variants:
                cfg = configs[tag]
                flow, prec = checkpoint_plan(tag)
                deps = (vae_path, prec, flow) if prec else (vae_path, flow)
                vdir = out / tag
                with Runtime(cfg, distributed=False) as runtime:
                    for budget in budgets:
                        solver, steps, inverse = point_settings(tag, cfg, budget, profile, profiles["inference"])
                        gpu = manifest["environment"]["gpu"] or "cpu"
                        platform_key = hashlib.sha256(f"{a.provider}|{str(runtime.device)}|{gpu}".encode()).hexdigest()[:8]
                        spec = f"{budget}-n{samples}-b{batch}-s{a.sample_seed}-{platform_key}"
                        point_dir = (vdir / "samples") if (smoke or calibration) else (vdir / "points" / spec)
                        name = f"{tag}_{spec}_sampling"
                        timing_path = point_dir / "timing.json"
                        artifacts = tuple(point_dir / f for f in ("images.npy", "labels.npy", "grid.png"))
                        if use_sampling:
                            with stage(name, runtime, timing_path, deps, artifacts, can_reuse=True) as run:
                                if run:
                                    sample(cfg, runtime, vae_path, samples, batch, point_dir,
                                           solver, steps, inverse, a.sample_seed,
                                           warmups=1 if smoke else 2, repeats=2 if smoke else 5)
                        if not verified_stage(out, manifest["runs"], name, timing_path, deps, artifacts):
                            raise RuntimeError(f"Cannot score unverified or partial sampling: {tag}/{spec}")
                        timing = json.loads(timing_path.read_text())
                        record = manifest["variants"][tag]
                        row = {"timing": str(timing_path.relative_to(out)),
                               "grid": str(artifacts[2].relative_to(out)), "total_nfe": timing["total_nfe"],
                               "sampling_spec": spec, "timing_provider": a.provider}
                        if use_scoring and not calibration:
                            score_spec = f"g{eval_count}-r{ref_count}"
                            metrics = point_dir / ("metrics.json" if smoke else f"metrics-{score_spec}.json")
                            tmp_metrics = metrics.with_name(metrics.stem + ".tmp.json")
                            with stage(f"{tag}_{spec}_{score_spec}_evaluation", runtime, metrics,
                                       artifacts[:2], can_reuse=True) as run:
                                if run:
                                    score(point_dir, tmp_metrics, runtime)
                                    tmp_metrics.replace(metrics)
                            row["metrics"] = str(metrics.relative_to(out))
                            record["point_versions"][f"{spec}-{score_spec}"] = row
                        elif calibration:
                            row["evidence_use"] = "engineering_only"
                        record["points"][budget] = row
                        write_json(manifest_path, manifest)
        manifest["status"] = (("trained" if training_complete else "training_partial") if a.phase == "train"
                              else "sampled" if a.phase == "sample" else "complete")
        manifest["phase_history"][-1]["status"] = manifest["status"]
    except BaseException:
        manifest["status"] = "failed"
        manifest["phase_history"][-1]["status"] = "failed"
        raise
    finally:
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
