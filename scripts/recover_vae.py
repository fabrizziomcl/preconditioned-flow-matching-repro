"""Explicit, read-only import of the single interrupted original seed-0 VAE."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil

ORIGINAL_RUN = "pfm-candidate-20261209-s0"
ORIGINAL_CHECKPOINT_HASHES = {
    "best.pt": "7e009a3f1f5b982764c9bea5fe22d93dfe387c9f86d39a9191b8d2693b432135",
    "last.pt": "16ef8a02452a85ef352e490776305d1b0aa9e0e2b1ee7ece1d25b24a792f3ca3",
}
ORIGINAL_RUNNER_SHA = "2adcb93d9f7e7d68d1b45200596eadc8b21b145bbd63bb3519c62b5dc2785701"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _require(ok, message):
    if not ok:
        raise RuntimeError(f"Refusing seed-0 recovery: {message}")


def restore_before_vae(out, original, manifest, config, torch):
    """Import a resumable state, not an initialized checkpoint or finished result."""
    _require(out != original and original.name == ORIGINAL_RUN and
             out.parent == original.parent and not original.is_symlink(), "unexpected run identity")
    origin = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    wrapper = json.loads((original / "candidate-wrapper.json").read_text(encoding="utf-8"))
    expected_sig = dict(manifest["training_signature"], training_source_sha256=ORIGINAL_RUNNER_SHA)
    _require(origin.get("training_signature") == expected_sig and
             origin.get("upstream") == manifest["upstream"] and origin.get("provider") == "modal",
             "original revision, profile, plan, or seed mismatch")
    _require(bool(origin.get("mnist_files")) and origin["mnist_files"] == manifest.get("mnist_files"),
             "original training data checksums do not match")
    _require(wrapper.get("seed") == 0 and wrapper.get("profile") == "candidate" and
             wrapper.get("provider") == "modal" and wrapper.get("requested_gpu") == "L4" and
             wrapper.get("status") in {"running", "interrupted"} and
             [s.get("stage") for s in wrapper.get("stages", [])] == ["vae"] and
             wrapper["stages"][0].get("status") in {"running", "interrupted"},
             "original wrapper did not stop in the initial VAE stage")
    spent = wrapper["stages"][0].get("wall_seconds")
    _require(isinstance(spent, (int, float)) and 0 < spent < 270 * 60,
             "original VAE elapsed time missing/out of cap")
    env = origin.get("environment", {})
    _require(env.get("gpu") == manifest["environment"].get("gpu") and
             "L4" in (env.get("gpu") or "") and
             all(env.get(k) == manifest["environment"].get(k) for k in ("torch", "torch_cuda", "torch_num_threads")),
             "training hardware or PyTorch environment mismatch")
    source = original / "shared" / "vae"
    dest = out / "shared" / "vae"
    _require(not dest.exists(), "destination VAE directory must not exist")
    _require(all(not p.is_symlink() for p in (original / "shared", source, out / "shared", dest)),
             "symlinked checkpoint path")
    for name in ("last.pt", "best.pt", "metrics.csv"):
        p = source / name
        _require(p.is_file() and not p.is_symlink(), f"missing or symlinked original {name}")
    keys = {"model", "optimizer", "scheduler", "scaler", "ema", "rng", "settings"}
    controls = {"save_every", "log_every", "save_at"}
    snapshots = {}
    for name in ("last.pt", "best.pt"):
        p = source / name
        if name in ORIGINAL_CHECKPOINT_HASHES:
            _require(sha(p) == ORIGINAL_CHECKPOINT_HASHES[name], f"source {name} does not match its independently verified hash")
        state = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        _require(keys <= state.keys() and (state.get("experiment"), state.get("stage")) == (config["experiment"], "vae")
                 and state.get("seed") == 0 and state.get("world_size") == 1 and state.get("device_type") == "cuda"
                 and type(state.get("index")) is int and 0 < state["index"] < config["vae"]["epochs"]
                 and state.get("dependencies") == {}
                 and all(state.get(k) is not None for k in ("model", "optimizer", "scaler")),
                 f"invalid training state for {name}")
        _require({k: v for k, v in state["settings"].items() if k not in controls} ==
                 {k: v for k, v in config["vae"].items() if k not in controls},
                 f"VAE settings or optimizer duration differ for {name}")
        _require(isinstance(state["rng"], list) and len(state["rng"]) == 1 and
                 {"python", "cpu", "cuda", "loader"} <= state["rng"][0].keys(),
                 f"incomplete RNG state for {name}")
        best = state.get("best")
        _require(isinstance(best, (float, int)) and math.isfinite(best), f"invalid best loss in {name}")
        snapshots[name] = {"index": state["index"], "best": best}
        del state
    last, best = snapshots["last.pt"], snapshots["best.pt"]
    _require(last["index"] == best["index"] == 46, "source index differs from the independently verified epoch 46")
    _require(best["index"] <= last["index"] and best["best"] == last["best"], "inconsistent best/last checkpoint pair")
    with (source / "metrics.csv").open(newline="", encoding="utf-8") as f:
        history = {int(row["epochs"]): row for row in csv.DictReader(f)}
    _require(last["index"] in history and best["index"] in history, "checkpoint epoch missing in original training history")
    dest.mkdir(parents=True)
    hashes = {}
    for name in ("last.pt", "best.pt", "metrics.csv"):
        old, new = source / name, dest / name
        hashes[name] = sha(old)
        if name in ORIGINAL_CHECKPOINT_HASHES:
            _require(hashes[name] == ORIGINAL_CHECKPOINT_HASHES[name], f"source {name} changed during validation")
        shutil.copyfile(old, new)
        _require(sha(new) == hashes[name], f"copied {name} hash mismatch")
    return {
        "source_run": ORIGINAL_RUN, "source_training_runner_sha256": ORIGINAL_RUNNER_SHA,
        "source_checkpoint_sha256": hashes, "from_epoch": last["index"], "best_epoch": best["index"],
        "original_vae_elapsed_seconds_including_replay": spent,
    }
