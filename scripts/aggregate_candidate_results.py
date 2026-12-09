#!/usr/bin/env python3
"""Aggregate only approved two-seed candidate evidence. No GPU, network, or uploads."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import mean

ARMS = ("matched", "nf", "fm")
SEEDS = (0, 1)
METRICS = ("fid", "mmd_squared", "precision", "recall")
LOWER = {"fid", "mmd_squared"}
TIMINGS = ("main_ms", "inverse_ms", "decode_ms", "end_to_end_ms", "samples_per_second")
UPSTREAM = "3ab9852d5f4db4f7ed1321dd0d370d3ef75abcc6"
LAUNCHER_REF = "f9af5a8cfe631b65cb62acb0bfeb727a9443d5c5"
RECOVERY_LAUNCHER_REF = "88d2d94388ff1383b2e89e9587cd046dc3732f76"
RUNNER = "2adcb93d9f7e7d68d1b45200596eadc8b21b145bbd63bb3519c62b5dc2785701"
RECOVERY_RUNNER = "7362379828a933853b7239f0a3763031c863946cf7ccf36d18cad26614c8fe14"
APPROVED_RUNNERS = (RUNNER, RECOVERY_RUNNER)
ORIGINAL_S0 = "pfm-candidate-20261209-s0"
APPROVED_RESUME_S0 = "pfm-candidate-20261209-recovery-s0"
ORIGINAL_S0_APP = "ap-V68p3kA9wiuMtW6TfOwnjd"
ORIGINAL_S0_VAE_SECONDS = 4434.954698295
ORIGINAL_S0_GROSS_USD = 1.32921594
ORIGINAL_S0_CHECKPOINT_INDEX = 46
ORIGINAL_S0_CHECKPOINTS = {
    "last.pt": "16ef8a02452a85ef352e490776305d1b0aa9e0e2b1ee7ece1d25b24a792f3ca3",
    "best.pt": "7e009a3f1f5b982764c9bea5fe22d93dfe387c9f86d39a9191b8d2693b432135",
}
CONFIG = "758ba0974f240f2bf981e612f10919bcd8dc60fb7ff8050079b40e8aa0368c17"
WEIGHTS = "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef"
CAPS = {"vae_epochs": 100, "main_epochs": 250, "nf_steps": 15000, "fm_pre_epochs": 250}
PARAMS = {"matched": 3372427, "nf": 3374401, "fm": 3372390}
STAGES = ("vae", "matched", "nf-pre", "nf-flow", "fm-pre", "fm-flow", "anchor-metrics", "equal-nfe-timing")
BUDGETS = (60, 120, 240)
DIGEST = re.compile(r"[0-9a-f]{64}")
IDENT = re.compile(r"pfm-candidate-([a-zA-Z0-9_-]{1,39})-s([01])")
STATES = {"unknown", "running", "complete", "sampled", "trained", "training_partial",
          "failed", "interrupted", "stopped_time_limit"}
MNIST_FILES = {"train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"}


class Rejected(ValueError):
    """Only fixed, public-safe reason labels should enter the report."""


def need(allowed, code):
    if not allowed:
        raise Rejected(code)


def safe_state(value):
    return value if isinstance(value, str) and value in STATES else "unknown"


def clean_path(root, relative):
    need(isinstance(relative, str), "missing-relative-artifact")
    rel = PurePosixPath(relative)
    need(not rel.is_absolute() and ".." not in rel.parts and "\\" not in relative
         and relative == rel.as_posix(), "unsafe-relative-artifact")
    path = (root / relative).resolve()
    need(path.is_relative_to(root.resolve()), "artifact-escapes-bundle")
    return path


def read_json(root, relative):
    path = clean_path(root, relative)
    try:
        with path.open("rb") as src:
            raw = src.read(16 * 1024 * 1024 + 1)
        need(len(raw) <= 16 * 1024 * 1024, "metadata-size-limit")
        row = json.loads(raw)
        need(isinstance(row, dict), "metadata-is-not-an-object")
        return row, hashlib.sha256(raw).hexdigest()
    except FileNotFoundError:
        raise Rejected("missing-artifact") from None
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise Rejected("unreadable-metadata") from None


def is_hash(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def sha_file(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def finite(value, code="nonfinite-or-invalid-number"):
    need(type(value) in (float, int) and math.isfinite(value), code)
    return value


def stage_record(manifest, tag):
    rows = manifest.get("runs")
    need(isinstance(rows, list), "missing-stage-ledger")
    row = next((r for r in reversed(rows) if isinstance(r, dict) and r.get("stage") == tag), None)
    need(row is not None and row.get("status") == "complete", "stage-not-completed")
    need(isinstance(row.get("inputs_sha256"), dict) and isinstance(row.get("output_sha256"), dict),
         "stage-hash-ledger-missing")
    return row


def verify_training(root, manifest):
    vae = "shared/vae/best.pt"
    paths = {"vae": vae}
    for arm in ARMS:
        if arm != "matched":
            paths[f"{arm}-pre"] = f"{arm}/preconditioner/{'best.pt' if arm == 'fm' else 'last.pt'}"
        paths[f"{arm}-flow"] = f"{arm}/flow/last.pt"
    deps, costs = {}, {}
    for phase, relative in paths.items():
        name = "shared_vae" if phase == "vae" else phase.replace("-pre", "_preconditioner").replace("-flow", "_flow")
        row = stage_record(manifest, name)
        value = row["output_sha256"].get(relative)
        need(row.get("artifact") == relative and is_hash(value) and row.get("sha256") == value,
             "invalid-training-artifact-marker")
        path = clean_path(root, relative)
        if path.is_file():
            need(sha_file(path) == value, "training-checkpoint-hash-mismatch")
        inputs = {} if phase == "vae" else {vae: deps[vae]}
        pre = phase.replace("-flow", "-pre")
        if phase.endswith("-flow") and pre in paths:
            inputs[paths[pre]] = deps[paths[pre]]
        need(row["inputs_sha256"] == inputs, "training-input-link-broken")
        wall = finite(row.get("wall_seconds"), "missing-training-stage-duration")
        need(wall > 0, "invalid-training-stage-duration")
        known = {"vae_latent_encoding", "nf_forward_transform", "fm_latent_cache_inclusive"}
        components = row.get("component_seconds_nonadditive", {})
        need(isinstance(components, dict), "invalid-training-component-durations")
        timings = {k: finite(v) for k, v in components.items() if k in known}
        need(all(v >= 0 for v in timings.values()), "invalid-training-component-durations")
        costs[phase] = {"wall_seconds": wall, "components_nonadditive_seconds": timings}
        deps[relative] = value
    return paths, deps, costs


def wrapper_scope(wrapper, seed):
    need(wrapper.get("profile") == "candidate" and wrapper.get("seed") == seed
         and wrapper.get("provider") == "modal" and wrapper.get("requested_gpu") == "L4",
         "wrapper-scope-mismatch")
    status = safe_state(wrapper.get("status"))
    rows = wrapper.get("stages")
    need(isinstance(rows, list) and len(rows) <= len(STAGES) and all(isinstance(r, dict) for r in rows),
         "wrapper-stage-ledger-invalid")
    need(tuple(row.get("stage") for row in rows) == STAGES[:len(rows)], "wrapper-stage-order-mismatch")
    for i, row in enumerate(rows):
        expected_phase = "train" if i < 6 else "evaluate" if i == 6 else "sample"
        need(row.get("phase") == expected_phase and row.get("budget") == ("sweep" if i == 7 else "g7-anchor")
             and row.get("sample_count") == (0 if i < 6 else 3000 if i == 6 else 130),
             "wrapper-stage-scope-mismatch")
    anchor_done = len(rows) >= 7 and all(r.get("status") == "complete" for r in rows[:7])
    all_done = status == "complete" and len(rows) == 8 and all(r.get("status") == "complete" for r in rows)
    return status, anchor_done, all_done, [
        {"stage": r["stage"], "status": safe_state(r.get("status"))} for r in rows
    ]


def manifest_scope(manifest, seed, anchor):
    needed_status = ("complete", "evaluate", "g7-anchor", 3000) if anchor else ("sampled", "sample", "sweep", 130)
    status, phase, budget, count = needed_status
    need(manifest.get("profile") == "candidate" and manifest.get("upstream") == UPSTREAM
         and manifest.get("evidence_use") == "candidate_not_verdict" and manifest.get("provider") == "modal"
         and manifest.get("phase") == phase and manifest.get("status") == status
         and manifest.get("training_complete") is True, "manifest-scope-mismatch")
    sig, train = manifest.get("signature", {}), manifest.get("training_signature", {})
    need(sig.get("profile") == "candidate" and sig.get("provider") == "modal"
         and sig.get("device") == "cuda" and sig.get("seed") == seed and sig.get("sample_seed") == 42
         and sig.get("budget") == budget and sig.get("phase") == phase and sig.get("batch_size") == 128
         and sig.get("num_samples") == count and sig.get("eval_samples") == count
         and sig.get("reference_samples") == count and sig.get("variants") == list(ARMS)
         and all(sig.get(k) == v for k, v in CAPS.items()), "phase-signature-mismatch")
    need(train.get("plan_version") == 2 and train.get("profile") == "candidate"
         and train.get("upstream") == UPSTREAM and train.get("seed") == seed
         and train.get("variants") == sorted(ARMS) and train.get("training_caps") == CAPS
         and train.get("training_source_sha256") in APPROVED_RUNNERS and train.get("profile_sha256") == CONFIG,
         "training-signature-or-source-mismatch")
    need(manifest.get("sample_counts") == {"generated": count, "independent_generated": count,
                                          "independent_reference": count}, "sample-count-mismatch")
    mnist = manifest.get("mnist_files", {})
    need(set(mnist) == MNIST_FILES and all(is_hash(v) for v in mnist.values()), "MNIST-file-provenance-missing")
    env, te = manifest.get("environment", {}), manifest.get("training_environment", {})
    need(env.get("gpu") in {"NVIDIA L4", "L4"} and te.get("gpu") == env["gpu"]
         and te.get("provider") == "modal" and env.get("torch") == te.get("torch")
         and env.get("torch_cuda") == te.get("torch_cuda"), "training-or-inference-hardware-mismatch")
    variants = manifest.get("variants", {})
    need(set(variants) == set(ARMS) and all(variants[a].get("parameters") == PARAMS[a]
         and variants[a].get("training_complete") is True for a in ARMS), "variant-capacity-mismatch")
    return {"mnist_sha256": mnist, "gpu": env["gpu"],
            "torch": env.get("torch"), "torch_cuda": env.get("torch_cuda")}


def verified_lineage(root, wrapper, manifest, seed):
    """Validate the only approved continuation against independently pinned provenance."""
    source = manifest["training_signature"]["training_source_sha256"]
    vae = stage_record(manifest, "shared_vae")
    advertised = ("recovery" in wrapper,
        "recovery_lineage" in manifest, "recovery_lineage" in vae)
    if not any(advertised):
        need(root.name != APPROVED_RESUME_S0, "approved-resume-is-missing-lineage")
        need(source != RECOVERY_RUNNER or root.name != ORIGINAL_S0, "recovery-used-original-run-id")
        return None
    need(all(advertised) and source == RECOVERY_RUNNER and seed == 0 and root.name != ORIGINAL_S0,
         "invalid-recovery-lineage-scope")
    outer, inner = wrapper.get("recovery"), manifest.get("recovery_lineage")
    need(isinstance(outer, dict) and set(outer) == {"source_run", "prior_vae_wall_seconds"}
         and outer["source_run"] == ORIGINAL_S0
         and finite(outer["prior_vae_wall_seconds"]) == ORIGINAL_S0_VAE_SECONDS,
         "invalid-recovery-wrapper-source")
    need(isinstance(inner, dict) and set(inner) == {"source_run", "source_training_runner_sha256",
         "source_checkpoint_sha256", "from_epoch", "best_epoch", "original_vae_elapsed_seconds_including_replay"}
         and vae.get("recovery_lineage") == inner and inner["source_run"] == ORIGINAL_S0
         and inner["source_training_runner_sha256"] == RUNNER,
         "recovery-manifest-source-disagrees")
    need(type(inner["from_epoch"]) is int and inner["from_epoch"] == ORIGINAL_S0_CHECKPOINT_INDEX
         and type(inner["best_epoch"]) is int and inner["best_epoch"] == ORIGINAL_S0_CHECKPOINT_INDEX
         and finite(inner["original_vae_elapsed_seconds_including_replay"]) == ORIGINAL_S0_VAE_SECONDS,
         "recovery-epoch-or-duration-mismatch")
    digests = inner["source_checkpoint_sha256"]
    need(isinstance(digests, dict) and set(digests) == {*ORIGINAL_S0_CHECKPOINTS, "metrics.csv"}
         and all(digests[name] == value for name, value in ORIGINAL_S0_CHECKPOINTS.items())
         and is_hash(digests["metrics.csv"]), "recovery-checkpoint-or-log-digest-mismatch")
    return {"source_run": ORIGINAL_S0, "source_app_id": ORIGINAL_S0_APP,
            "source_training_runner_sha256": RUNNER,
            "source_checkpoint_sha256": dict(digests),
            "resume_after_completed_vae_epochs": ORIGINAL_S0_CHECKPOINT_INDEX,
            "original_vae_elapsed_seconds_including_replay": ORIGINAL_S0_VAE_SECONDS,
            "original_app_posted_gross_usd": ORIGINAL_S0_GROSS_USD,
            "original_app_cost_source": "Modal billing report --for today --json (2026-12-09 UTC)"}


def check_sampling(root, manifest, arm, budget, paths, deps):
    point = manifest["variants"][arm].get("points", {}).get(budget, {})
    anchor = budget == "g7-anchor"
    n = 3000 if anchor else 130
    spec = point.get("sampling_spec")
    need(isinstance(spec, str) and re.fullmatch(rf"{re.escape(budget)}-n{n}-b128-s42-[0-9a-f]{{8}}", spec)
         and point.get("timing_provider") == "modal", "sampling-spec-mismatch")
    prefix = f"{arm}/points/{spec}"
    timing_path = f"{prefix}/timing.json"
    need(point.get("timing") == timing_path and point.get("grid") == f"{prefix}/grid.png",
         "unexpected-sampling-artifact-path")
    record = stage_record(manifest, f"{arm}_{spec}_sampling")
    expected_inputs = {paths["vae"]: deps[paths["vae"]],
                       paths[f"{arm}-flow"]: deps[paths[f"{arm}-flow"]]}
    if arm != "matched":
        expected_inputs[paths[f"{arm}-pre"]] = deps[paths[f"{arm}-pre"]]
    need(record["inputs_sha256"] == expected_inputs, "sampling-checkpoint-link-broken")
    timing, timing_hash = read_json(root, timing_path)
    names = {f"{prefix}/{leaf}" for leaf in ("timing.json", "grid.png", "images.npy", "labels.npy")}
    out = record["output_sha256"]
    need(record.get("artifact") == timing_path and record.get("sha256") == timing_hash
         and out.get(timing_path) == timing_hash and set(out) == names and all(is_hash(v) for v in out.values()),
         "sampling-marker-or-timing-hash-mismatch")
    omitted = []
    for relative in sorted(names - {timing_path}):
        path = clean_path(root, relative)
        if path.is_file():
            need(sha_file(path) == out[relative], "sampling-payload-hash-mismatch")
        else:
            omitted.append(PurePosixPath(relative).name)
    expected_total = (120 if arm == "fm" else 60) if anchor else int(budget.rsplit("-", 1)[1])
    expected_inverse = (60 if anchor else 4 * (expected_total // 8)) if arm == "fm" else 0
    expected_main = expected_total - expected_inverse
    expected_kind = {"matched": "none", "nf": "normalizing_flow", "fm": "flow_matching"}[arm]
    need(timing.get("gpu") == manifest["environment"]["gpu"]
         and timing.get("device") in {"cuda", "cuda:0"} and timing.get("num_samples") == n
         and timing.get("batch_size") == 128 and timing.get("seed") == 42
         and timing.get("warmups") == 2 and timing.get("end_to_end_repeats") == 5
         and timing.get("main_solver") == "rk4" and timing.get("main_steps") * 4 == expected_main
         and timing.get("main_nfe") == expected_main and timing.get("inverse_nfe") == expected_inverse
         and timing.get("inverse_steps") * 4 == expected_inverse and timing.get("total_nfe") == expected_total
         and timing.get("inverse_solver") == ("rk4" if arm == "fm" else None)
         and timing.get("inverse_kind") == expected_kind
         and point.get("total_nfe") == expected_total, "timing-scope-mismatch")
    values = {k: finite(timing.get(k)) for k in TIMINGS}
    raw = timing.get("end_to_end_ms_raw")
    need(isinstance(raw, list) and len(raw) == 5 and all(finite(v) > 0 for v in raw)
         and all(v > 0 if k != "inverse_ms" or arm != "matched" else v == 0 for k, v in values.items())
         and math.isclose(values["end_to_end_ms"], sorted(raw)[2], rel_tol=1e-7)
         and math.isclose(values["samples_per_second"], 128000 / values["end_to_end_ms"], rel_tol=1e-7),
         "invalid-timing-measurements")
    return ({"total_ode_nfe": expected_total, "main_ode_nfe": expected_main,
             "inverse_ode_nfe": expected_inverse, "nf_direct_inverse": arm == "nf",
             "end_to_end_ms_raw": raw, **values}, prefix, out, omitted)


def check_scores(root, manifest, arm, point_metrics_path, prefix, out):
    metric_path = f"{prefix}/metrics-g3000-r3000.json"
    need(point_metrics_path == metric_path, "unexpected-quality-artifact-path")
    score, metric_hash = read_json(root, metric_path)
    spec = PurePosixPath(prefix).name
    row = stage_record(manifest, f"{arm}_{spec}_g3000-r3000_evaluation")
    expected = {f"{prefix}/{name}": out[f"{prefix}/{name}"] for name in ("images.npy", "labels.npy")}
    need(row["inputs_sha256"] == expected and row.get("artifact") == metric_path
         and row.get("sha256") == metric_hash and row["output_sha256"] == {metric_path: metric_hash},
         "quality-marker-or-input-hash-mismatch")
    extractor = score.get("extractor", {})
    need(score.get("protocol") == "independent/inception-v3-imagenet" and score.get("paper_protocol") is False
         and extractor.get("dimensions") == 2048 and extractor.get("weights_sha256") == WEIGHTS
         and extractor.get("weights") == "IMAGENET1K_V1" and score.get("reference_split") == "torchvision MNIST test"
         and score.get("n_reference") == score.get("n_generated") == 3000
         and score.get("evaluation_seed") == 42 and score.get("generated_selection") == "balanced by conditioning label"
         and score.get("reference_selection") == "balanced by digit"
         and score.get("generated_conditioning_histogram") == score.get("reference_conditioning_histogram")
             == {str(i): 300 for i in range(10)}, "independent-metric-scope-mismatch")
    provenance = {key: score.get(key) for key in (
        "reference_pixels_sha256", "reference_indices_sha256", "generated_pixels_sha256",
        "generated_indices_sha256")}
    need(all(is_hash(v) for v in provenance.values()), "quality-provenance-digests-missing")
    allowed = {k: score.get(k, {}) for k in ("fid_settings", "mmd_settings", "pr_settings")}
    need(allowed["fid_settings"].get("covariance_ddof") == 1
         and allowed["fid_settings"].get("precision") == "float64"
         and allowed["fid_settings"].get("finite_sample_correction") is False
         and allowed["mmd_settings"].get("kernel") == "single Gaussian RBF"
         and allowed["mmd_settings"].get("estimator") == "unbiased MMD-squared U statistic (can be negative)"
         and allowed["mmd_settings"].get("reported_scaling") == 1
         and finite(allowed["mmd_settings"].get("bandwidth_sigma")) > 0
         and allowed["pr_settings"].get("method") == "Kynkäänniemi et al. (2019)"
         and allowed["pr_settings"].get("radii") == "exact Euclidean kNN, excluding self"
         and allowed["pr_settings"].get("k") == 3, "independent-metric-settings-mismatch")
    metrics = score.get("metrics", {})
    need(set(metrics) == set(METRICS), "independent-quality-metrics-missing")
    values = {k: finite(metrics[k]) for k in METRICS}
    need(values["fid"] >= 0 and all(0 <= values[k] <= 1 for k in ("precision", "recall")),
         "quality-number-out-of-range")
    shared = {
        "reference_pixels_sha256": provenance["reference_pixels_sha256"],
        "reference_indices_sha256": provenance["reference_indices_sha256"],
        "generated_indices_sha256": provenance["generated_indices_sha256"],
        "extractor_weight_sha256": WEIGHTS,
        "mmd_bandwidth_sigma": allowed["mmd_settings"]["bandwidth_sigma"],
        "reference_split": "MNIST official test; reference images also occur in latent training",
        "eval_seed": 42, "n_reference": 3000, "n_generated": 3000,
    }
    return values, shared, provenance["generated_pixels_sha256"]


def inspect(root, entry, synthetic):
    identity = IDENT.fullmatch(root.name)
    need(identity is not None, "bundle-directory-must-be-native-run-id")
    seed = int(identity.group(2))
    entry["seed"] = seed
    wrapper, wrapper_hash = read_json(root, "candidate-wrapper.json")
    entry["status"] = safe_state(wrapper.get("status"))
    need((wrapper.get("synthetic_fixture") is True) == synthetic, "synthetic-fixture-mode-mismatch")
    status, anchor_ok, wrapper_done, statuses = wrapper_scope(wrapper, seed)
    entry.update(status=status, phase_status=statuses)
    need(anchor_ok, "anchor-not-complete")
    anchor, anchor_hash = read_json(root, "candidate-anchor-manifest.json")
    provenance = manifest_scope(anchor, seed, anchor=True)
    source = anchor["training_signature"]["training_source_sha256"]
    lineage = verified_lineage(root, wrapper, anchor, seed)
    paths, deps, costs = verify_training(root, anchor)
    result = {"seed": seed, "classification": "preliminary_anchor", "provenance": dict(provenance),
              "training_cost_by_stage": costs,
              "checkpoint_sha256": {phase: deps[name] for phase, name in paths.items()},
              "omitted_training_payload": [phase for phase, name in paths.items()
                                           if not clean_path(root, name).is_file()],
              "anchor": {}, "timing_only_sweep": {},
              "metadata_sha256": {"wrapper": wrapper_hash, "anchor_manifest": anchor_hash},
              "omitted_payload": {}, "training_runner_sha256": source,
              "expected_launcher_ref": RECOVERY_LAUNCHER_REF if source == RECOVERY_RUNNER else LAUNCHER_REF}
    if lineage is not None:
        costs["vae"]["previous_cancelled_attempt_wall_seconds"] = ORIGINAL_S0_VAE_SECONDS
        costs["vae"]["combined_wall_seconds_including_replay"] = costs["vae"]["wall_seconds"] + ORIGINAL_S0_VAE_SECONDS
        result["recovery_lineage"] = lineage
    score_provenance = None
    for arm in ARMS:
        timing, prefix, out, omitted = check_sampling(root, anchor, arm, "g7-anchor", paths, deps)
        point = anchor["variants"][arm]["points"]["g7-anchor"]
        values, shared, image_hash = check_scores(root, anchor, arm, point.get("metrics"), prefix, out)
        if score_provenance is None:
            score_provenance = shared
        need(score_provenance == shared, "reference-or-evaluation-disagrees-within-seed")
        result["anchor"][arm] = {"quality": values, "timing": timing, "generated_pixels_sha256": image_hash}
        if omitted:
            result["omitted_payload"][f"{arm}/g7-anchor"] = omitted
    result["provenance"].update(score_provenance)
    if not wrapper_done:
        entry["reason"] = "verified-anchor-but-wrapper-or-sweep-incomplete"
        return result
    try:
        latest, final_hash = read_json(root, "manifest.json")
        need(manifest_scope(latest, seed, anchor=False) == provenance,
             "anchor-and-sweep-provenance-disagree")
        need(latest["training_signature"]["training_source_sha256"] == source
             and latest.get("recovery_lineage") == anchor.get("recovery_lineage")
             and verified_lineage(root, wrapper, latest, seed) == lineage,
             "anchor-and-sweep-runner-or-lineage-disagrees")
        fp, fd, _ = verify_training(root, latest)
        need(fp == paths and fd == deps, "anchor-and-sweep-training-hashes-disagree")
        for b in BUDGETS:
            budget = f"total-nfe-{b}"
            for arm in ARMS:
                row, _, _, omitted = check_sampling(root, latest, arm, budget, paths, deps)
                need(not latest["variants"][arm]["points"][budget].get("metrics"),
                     "untargeted-quality-in-timing-only-sweep")
                result["timing_only_sweep"].setdefault(str(b), {})[arm] = row
                if omitted:
                    result["omitted_payload"][f"{arm}/{budget}"] = omitted
        result["metadata_sha256"]["final_manifest"] = final_hash
        result["classification"] = "complete_candidate"
        return result
    except (Rejected, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        # All-or-nothing sweep evidence. No mixed measurements from a partial ledger.
        result["timing_only_sweep"] = {}
        entry["reason"] = str(exc) if isinstance(exc, Rejected) else "malformed-sweep-evidence-shape"
        return result


def explicit_diagnostics(roots):
    result = []
    for directory in roots:
        entry = {"classification": "engineering_only", "profile": "unknown", "status": "unknown"}
        try:
            row, manifest_hash = read_json(directory, "manifest.json")
            need(row.get("profile") in {"smoke", "calibration"} or row.get("evidence_use") == "engineering_only",
                 "not-an-engineering-diagnostic")
            entry["profile"] = row.get("profile") if row.get("profile") in {"smoke", "calibration"} else "preflight"
            entry["status"] = safe_state(row.get("status"))
            entry["manifest_sha256"] = manifest_hash
        except Rejected as exc:
            entry["reason"] = str(exc)
        result.append(entry)
    return result


def paired(seeds):
    result = {}
    for arm in ("nf", "fm"):
        stats = {}
        supports = []
        for metric in METRICS:
            deltas = []
            for run in seeds:
                data = run["anchor"]
                val = data[arm]["quality"][metric] - data["matched"]["quality"][metric]
                deltas.append({"seed": run["seed"], "delta": val})
                supports.append(val < 0 if metric in LOWER else val > 0)
            numbers = [row["delta"] for row in deltas]
            stats[metric] = {"learned_minus_matched": deltas, "mean": mean(numbers),
                             "observed_range": [min(numbers), max(numbers)], "improves_if": "negative" if metric in LOWER else "positive"}
        result[arm] = {"metrics": stats, "all_metrics_improved_in_both_seeds": all(supports)}
    return result


def aggregate(candidates, diagnostics=(), *, preliminary=False, synthetic=False):
    attempts, evidence = [], []
    candidates = list(map(Path, candidates))
    for idx, directory in enumerate(candidates, 1):
        entry = {"attempt": idx, "status": "unknown"}
        attempts.append(entry)
        try:
            evidence.append(inspect(directory, entry, synthetic))
        except (Rejected, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
            # Exceptions originating in uploaded malformed shapes may include private values.
            entry["reason"] = str(exc) if isinstance(exc, Rejected) else "malformed-evidence-shape"
    evidence.sort(key=lambda row: row["seed"])
    complete = [row for row in evidence if row["classification"] == "complete_candidate"]
    approved_pair = len(candidates) == 2 and [run["seed"] for run in complete] == list(SEEDS)
    if approved_pair:
        approved_pair = (complete[0]["provenance"] == complete[1]["provenance"]
                         and complete[0]["training_runner_sha256"] == complete[1]["training_runner_sha256"]
                         and all(complete[0]["checkpoint_sha256"][phase] != complete[1]["checkpoint_sha256"][phase]
                                 for phase in complete[0]["checkpoint_sha256"]))
        if not approved_pair:
            attempts.append({"status": "failed", "reason": "two-seed-provenance-mismatch"})
    results = {
        "schema": "pfm-private-candidate-results/1",
        "status": ("synthetic_fixture" if synthetic else "complete_candidate" if approved_pair else
                   "preliminary" if evidence else "insufficient_verified_candidate_evidence"),
        "synthetic_fixture": synthetic,
        "scope_complete_verified": approved_pair and not synthetic,
        "scope": {
            "candidate_launcher_ref": LAUNCHER_REF, "upstream_commit": UPSTREAM, "expected_training_seeds": list(SEEDS),
            "recovery_launcher_ref": RECOVERY_LAUNCHER_REF,
            "approved_training_runner_sha256": list(APPROVED_RUNNERS),
            "modes": {"g7_anchor_n": 3000, "timing_only_n": 130, "matched_total_ode_nfe": list(BUDGETS)},
            "training_caps": CAPS, "sample_seed": 42, "parameters": PARAMS,
        },
        "attempts": attempts, "engineering_diagnostics": explicit_diagnostics(map(Path, diagnostics)),
        "candidate_runs": evidence if (preliminary or approved_pair) else [],
        "paired_seed_deltas": {},
        "verdict": {
            "submission_category": "inconclusive",
            "evidence_interpretation": "inconclusive",
            "rule": ("Directional support only when both learned variants improve every measured metric "
                     "against the matched baseline in both complete training seeds. Ties or mixed signs "
                     "are inconclusive. No inference of statistical significance, equivalence, or falsification."),
            "limitations": [
                "Two seeds are descriptive only: individual paired deltas, their mean and observed range; no powered interval.",
                "Candidate training caps and reconstructed enlarged baseline are not exact paper protocol.",
                "Official test reference overlaps latent training. Independent Inception metrics use a fixed 3,000/3,000 per seed and do not authenticate the paper's metric definitions.",
                "Appendix G.7-inspired 60/60 anchor is not authenticated Table 1 sampler settings.",
                "Matched-NFE sweep is timing-only, not quality at matched latency, and NF has one extra direct inverse outside ODE NFE.",
                "Missing image/checkpoint payloads leave hash-link checks, not standalone recomputation.",
            ],
        },
    }
    if approved_pair and not synthetic:
        results["paired_seed_deltas"] = paired(complete)
        if all(row["all_metrics_improved_in_both_seeds"] for row in results["paired_seed_deltas"].values()):
            results["verdict"]["evidence_interpretation"] = "directional_support_in_bounded_candidate_only"
    if synthetic:
        results["synthetic_pair_exercise"] = paired(complete) if approved_pair else {}
        for run in results["candidate_runs"]:
            run["classification"] = ("synthetic_fixture_full_scope" if run["classification"] == "complete_candidate"
                                     else "synthetic_fixture_preliminary")
        results["verdict"]["evidence_interpretation"] = "test_fixture_not_evidence"
    return results, approved_pair


def markdown(result):
    lines = ["# PFM candidate reproduction report", ""]
    if result["synthetic_fixture"]:
        lines += ["**SYNTHETIC TEST FIXTURE. No row is an experimental result.**", ""]
    elif result["status"] != "complete_candidate":
        lines += ["**Preliminary or incomplete. Do not cite as a reproduction or submit as verified.**", ""]
    verdict = result["verdict"]
    lines += [f"Status: `{result['status']}`", "",
              f"Interpretation: `{verdict['evidence_interpretation']}`. Submission category: **inconclusive**.",
              "", "## Attempts and engineering checks", ""]
    for row in result["attempts"]:
        lines.append(f"- Attempt {row.get('attempt', 'scope check')}; seed {row.get('seed', 'unknown')}: "
                     f"{row['status']}" + (f" ({row['reason']})" if "reason" in row else ""))
    for row in result["engineering_diagnostics"]:
        lines.append(f"- Engineering diagnostic ({row['profile']}): {row['status']}; not used as claim evidence.")
    for run in result["candidate_runs"]:
        lines += ["", f"## Seed {run['seed']} ({run['classification']})", "",
                  "G.7-inspired anchor, independently scored 3,000/3,000. End-to-end latency is the median for batch 128.",
                  "", "| Arm | FID | MMD² | Precision | Recall | ODE NFE | End-to-end ms |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm, row in run["anchor"].items():
            v, timing = row["quality"], row["timing"]
            lines.append(f"| {arm} | " + " | ".join(f"{v[k]:.6g}" for k in METRICS)
                         + f" | {timing['total_ode_nfe']} | {timing['end_to_end_ms']:.3f} |")
        if run["timing_only_sweep"]:
            lines += ["", "Matched total ODE NFE sweep **timing only**, batch 128, no generated-quality metrics.",
                      "", "| ODE NFE | Matched ms | NF ms | FM ms |", "|---:|---:|---:|---:|"]
            for b, value in run["timing_only_sweep"].items():
                lines.append(f"| {b} | " + " | ".join(f"{value[a]['end_to_end_ms']:.3f}" for a in ARMS) + " |")
        lines += ["", "Training stage wall seconds (shared VAE counted once). The JSON preserves non-additive timings:",
                  "", "| Stage | Seconds |", "|---|---:|"]
        for stage, data in run["training_cost_by_stage"].items():
            lines.append(f"| {stage} | {data['wall_seconds']:.3f} |")
        if "recovery_lineage" in run:
            recovery, vae = run["recovery_lineage"], run["training_cost_by_stage"]["vae"]
            lines += [
                "", f"Seed 0 resumed from the verified checkpoint after "
                f"{recovery['resume_after_completed_vae_epochs']} completed VAE epochs. The earlier cancelled "
                f"VAE stage took {vae['previous_cancelled_attempt_wall_seconds']:.3f} s; combined VAE stage wall "
                f"time was {vae['combined_wall_seconds_including_replay']:.3f} s, including replay. "
                f"These are not inference timings. Modal posted US${recovery['original_app_posted_gross_usd']:.6f} gross "
                "for the entire original cancelled attempt; that amount is not a phase-only charge or an out-of-pocket charge.",
                "The checkpoint records the training state; bitwise equivalence across GPU containers was not established.",
            ]
    if result["paired_seed_deltas"]:
        lines += ["", "## Paired deltas (learned minus enlarged baseline)", "",
                  "Observed range is not a confidence interval; n=2.", "",
                  "| Arm | Metric | Seed 0 | Seed 1 | Mean | Observed range |", "|---|---|---:|---:|---:|---:|"]
        for arm, row in result["paired_seed_deltas"].items():
            for k, values in row["metrics"].items():
                a, b = (d["delta"] for d in values["learned_minus_matched"])
                lo, hi = values["observed_range"]
                lines.append(f"| {arm} | {k} | {a:.6g} | {b:.6g} | {values['mean']:.6g} | [{lo:.6g}, {hi:.6g}] |")
    lines += ["", "## Limits", "", f"- {verdict['rule']}"]
    lines += [f"- {item}" for item in verdict["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", type=Path, action="append", default=[],
                     help="Native per-seed export root; repeat for both seeds")
    cli.add_argument("--diagnostic", type=Path, action="append", default=[],
                     help="Optional smoke or calibration roots, never used as evidence")
    cli.add_argument("--allow-preliminary", action="store_true",
                     help="Write an explicitly preliminary report without paired inference")
    cli.add_argument("--synthetic-fixtures", action="store_true",
                     help="Mark test evidence as synthetic; no experimental verdict can be emitted")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args(argv)
    result, complete = aggregate(args.candidate, args.diagnostic, preliminary=args.allow_preliminary,
                                 synthetic=args.synthetic_fixtures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {"results.json": json.dumps(result, indent=2, allow_nan=False) + "\n", "REPORT.md": markdown(result)}
    for name, contents in files.items():
        dst = args.output_dir / name
        tmp = dst.with_name(name + ".tmp")
        tmp.write_text(contents, encoding="utf-8")
        tmp.replace(dst)
    if not complete and not args.allow_preliminary:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
