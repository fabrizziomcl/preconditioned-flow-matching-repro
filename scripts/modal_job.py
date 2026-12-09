"""Staged Modal launcher. Never run without explicit authorization for resource use."""
import hashlib
import json
import math
import os
import re
import shutil
import signal
import tempfile
import subprocess
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/pfm")
VOLUME_MOUNT = Path("/repro")
GPU = "L4"
MAX_SECONDS = 8 * 60 * 60
APP = modal.App("pfm-table1-reproduction")
PILOT_MAX_SECONDS = 15 * 60
CALIBRATION_MAX_SECONDS = 12 * 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(ROOT / "env" / "requirements.txt"))
    .add_local_dir(ROOT / "env", (REMOTE / "env").as_posix())
    .add_local_dir(ROOT / "configs", (REMOTE / "configs").as_posix())
    .add_local_dir(ROOT / "scripts", (REMOTE / "scripts").as_posix(), ignore=["__pycache__"])
)
artifacts = modal.Volume.from_name("pfm-table1-artifacts", create_if_missing=False)


def _validate_shell_script(script: Path) -> None:
    """Run only when the checkout or remote mount is known to exist."""
    if b"\r" in script.read_bytes():
        raise RuntimeError(
            "env/setup.sh has CRLF line endings, which Linux Bash cannot run. "
            "On Windows use a fresh git -c core.autocrlf=false clone; verify "
            "git ls-files --eol env/setup.sh shows w/lf before starting Modal."
        )


def _run(run_id: str, seed: int, max_minutes: int, budget: str, resume: bool, profile: str) -> None:
    import json

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", run_id):
        raise ValueError("Use a simple, nonidentifying run ID")
    limit = max_minutes * 60
    ceiling = {"smoke": PILOT_MAX_SECONDS, "calibration": CALIBRATION_MAX_SECONDS, "full": MAX_SECONDS}[profile]
    if not 60 <= limit <= ceiling - 120:
        raise ValueError("Wall-clock allowance must leave two minutes for shutdown and upload")
    out = VOLUME_MOUNT / "runs" / run_id
    if out.exists() and not resume:
        raise FileExistsError("Use a new run ID or opt in to resume")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PFM_UPSTREAM="/tmp/pfm-upstream", PYTHONUNBUFFERED="1")
    start = time.monotonic()
    # Calibration checkpoints are incompatible with scientific runs and never
    # land in the private volume. Preserve only lightweight diagnostic evidence.
    calibration_temp = tempfile.TemporaryDirectory(prefix="pfm-calibration-") if profile == "calibration" else None
    run_out = Path(calibration_temp.name) if calibration_temp is not None else out
    state = {"provider": "modal", "gpu_requested": GPU, "authorized_subprocess_minutes": max_minutes,
             "seed": seed, "sampling_budget": budget, "status": "running", "profile": profile}
    statefile = out / "modal-wrapper.json"
    statefile.write_text(json.dumps(state, indent=2) + "\n")
    with (out / "modal-wrapper.log").open("a", buffering=1) as log:
        try:
            _validate_shell_script(REMOTE / "env" / "setup.sh")
            subprocess.run(["bash", "env/setup.sh"], cwd=REMOTE, env=dict(env, PFM_SKIP_PIP="1"), check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=limit)
            elapsed = time.monotonic() - start
            remaining = limit - elapsed
            if remaining <= 0:
                raise TimeoutError("No runtime remains after setup")
            cmd = [sys.executable, "scripts/run_experiment.py", "--profile", profile,
                   "--device", "cuda", "--provider", "modal", "--output", str(run_out),
                   "--data-dir", str(VOLUME_MOUNT / "mnist"), "--seed", str(seed),
                   "--budget", budget, "--threads", "4"]
            if resume:
                cmd.append("--resume")
            subprocess.run(cmd, cwd=REMOTE, env=env, check=True, stdout=log,
                           stderr=subprocess.STDOUT, timeout=remaining)
            state["status"] = "complete"
        except (subprocess.TimeoutExpired, TimeoutError):
            state["status"] = "stopped_time_limit"
            raise
        except Exception as exc:
            state.update(status="failed", error_type=type(exc).__name__)
            print(f"{type(exc).__name__}: {exc}", file=log)
            raise
        finally:
            state["elapsed_seconds_in_wrapper"] = time.monotonic() - start
            statefile.write_text(json.dumps(state, indent=2) + "\n")
            if calibration_temp is not None:
                try:
                    keep = [run_out / "manifest.json", run_out / "pip-freeze.txt",
                            *run_out.glob("logs/*.log"), *run_out.glob("*/resolved_config.yaml"),
                            *run_out.glob("*/samples/timing.json")]
                    for path in keep:
                        if path.is_file():
                            dest = out / path.relative_to(run_out)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, dest)
                finally:
                    calibration_temp.cleanup()
            artifacts.commit()


GPU_CONFIG = dict(image=image, gpu=GPU, cpu=4.0, memory=16384, max_containers=1,
                  volumes={VOLUME_MOUNT.as_posix(): artifacts}, retries=0)


@APP.function(timeout=PILOT_MAX_SECONDS, **GPU_CONFIG)
def pilot(run_id: str, max_minutes: int) -> None:
    _run(run_id, 0, max_minutes, "common", False, "smoke")


@APP.function(timeout=CALIBRATION_MAX_SECONDS, **GPU_CONFIG)
def calibrate(run_id: str, max_minutes: int) -> None:
    _run(run_id, 0, max_minutes, "common", False, "calibration")


@APP.local_entrypoint()
def calibration(run_id: str, max_minutes: int = 10, authorized: bool = False):
    if not authorized or not 1 <= max_minutes <= 10 or not run_id.startswith("pfm-calibration-"):
        raise ValueError("Require explicit credits-only approval, a pfm-calibration- run ID, and at most 10 active minutes")
    _validate_shell_script(ROOT / "env" / "setup.sh")
    calibrate.remote(run_id, max_minutes)


@APP.function(timeout=MAX_SECONDS, **GPU_CONFIG)
def reproduce(run_id: str, seed: int, max_minutes: int, budget: str, resume: bool) -> None:
    _run(run_id, seed, max_minutes, budget, resume, "full")


@APP.local_entrypoint()
def smoke(run_id: str, max_minutes: int = 13, authorized: bool = False):
    if not authorized or not 1 <= max_minutes <= 13:
        raise ValueError("Require an approved credits-only pilot of up to 13 active minutes")
    pilot.remote(run_id, max_minutes)


@APP.local_entrypoint()
def main(run_id: str, max_minutes: int, authorized: bool = False, seed: int = 0,
         budget: str = "all", resume: bool = False):
    if not authorized:
        raise RuntimeError("Do not launch before the owner approves the specific paid run")
    if not 1 <= max_minutes <= (MAX_SECONDS - 120) // 60:
        raise ValueError("Specify an approved wall-clock allowance in minutes")
    if budget not in ("common", "matched-nfe", "native", "all"):
        raise ValueError("Invalid inference sweep")
    reproduce.remote(run_id, seed, max_minutes, budget, resume)


# Private, fixed-scope two-seed candidate. A single invocation runs one seed.
# The local coordinator takes a workspace-wide private lease before dispatch,
# rather than relying on max_containers (which is scoped to an app/function).
CANDIDATE_TIMEOUT_S = 16 * 60 * 60
CANDIDATE_SHUTDOWN_RESERVE_S = 120
CANDIDATE_SAMPLE_SEED = 42  # Pair the generated noise/labels and references across both training seeds.
CANDIDATE_LEASE_NAME = "pfm-table1-candidate-lease"
CANDIDATE_LEASE_KEY = "pfm-table1-candidate-active"
CANDIDATE_PREFLIGHT_TIMEOUT_S = 35 * 60
CANDIDATE_PREFLIGHT_ACTIVE_S = 30 * 60
CANDIDATE_PREFLIGHT_ID = "pfm-candidate-preflight-20261209"
CANDIDATE_PREFLIGHT_PLAN = (
    ("vae", "train", "g7-anchor", 5, 100),
    ("matched", "train", "g7-anchor", 3, 100),
    ("nf-pre", "train", "g7-anchor", 2, 100),
    ("nf-flow", "train", "g7-anchor", 3, 100),
    ("fm-pre", "train", "g7-anchor", 3, 100),
    ("fm-flow", "train", "g7-anchor", 8, 100),
    ("anchor-metrics", "evaluate", "g7-anchor", 5, 100),
)
CANDIDATE_LEASE_OWNER = "fabrizziomcl/pfm-table1"
CANDIDATE_PLAN = (
    ("vae", "train", "g7-anchor", 270, 3000),
    ("matched", "train", "g7-anchor", 120, 3000),
    ("nf-pre", "train", "g7-anchor", 270, 3000),
    ("nf-flow", "train", "g7-anchor", 120, 3000),
    ("fm-pre", "train", "g7-anchor", 105, 3000),
    ("fm-flow", "train", "g7-anchor", 45, 3000),
    ("anchor-metrics", "evaluate", "g7-anchor", 20, 3000),
    ("equal-nfe-timing", "sample", "sweep", 10, 130),
)


def _validate_candidate_identity(run_id: str, seed: int) -> None:
    if seed not in (0, 1) or not re.fullmatch(rf"pfm-candidate-[a-zA-Z0-9_-]{{1,39}}-s{seed}", run_id):
        raise ValueError("Use a new pfm-candidate-…-s0 or -s1 run ID matching paired seed 0 or 1")


def _candidate_command(out: Path, seed: int, index: int, row: tuple, preflight: bool = False) -> list[str]:
    stage, phase, budget, _, count = row
    epochs = ("1", "1", "10", "1") if preflight else ("100", "250", "15000", "250")
    cmd = [
        sys.executable, "scripts/run_experiment.py", "--profile", "candidate",
        "--output", str(out), "--device", "cuda", "--provider", "modal",
        "--data-dir", str(VOLUME_MOUNT / "mnist"), "--threads", "4",
        "--seed", str(seed), "--sample-seed", str(CANDIDATE_SAMPLE_SEED),
        "--variants", "matched", "nf", "fm",
        "--phase", phase, "--budget", budget, "--num-samples", str(count),
        "--batch-size", "128", "--eval-samples", str(count), "--reference-samples", str(count),
        "--vae-epochs", epochs[0], "--main-epochs", epochs[1], "--nf-steps", epochs[2],
        "--fm-pre-epochs", epochs[3],
    ]
    if phase == "train":
        cmd.extend(("--train-stages", stage))
    if index > 0:
        cmd.append("--resume")  # across completed chunks of this invocation only; no automatic retries.
    return cmd


def _candidate_verify_anchor(anchor: dict, seed: int, runner_sha: str, config_sha: str) -> None:
    signature = anchor.get("training_signature", {})
    phase = anchor.get("signature", {})
    expected_caps = {"vae_epochs": 100, "main_epochs": 250, "nf_steps": 15000, "fm_pre_epochs": 250}
    if (anchor.get("profile") != "candidate" or anchor.get("status") != "complete"
        or anchor.get("phase") != "evaluate" or anchor.get("training_complete") is not True
        or anchor.get("sample_counts") != {
            "generated": 3000, "independent_generated": 3000, "independent_reference": 3000
        }
        or signature.get("profile") != "candidate" or signature.get("seed") != seed
        or signature.get("training_caps") != expected_caps
        or signature.get("training_source_sha256") != runner_sha
        or signature.get("profile_sha256") != config_sha
        or phase.get("seed") != seed or phase.get("sample_seed") != CANDIDATE_SAMPLE_SEED
        or phase.get("budget") != "g7-anchor"
        or set(anchor.get("variants", {})) != {"matched", "nf", "fm"}):
        raise RuntimeError("Candidate primary metrics do not match the authorized size, scope, or source")
    for tag, entry in anchor["variants"].items():
        raw = entry.get("points", {}).get("g7-anchor", {}).get("metrics")
        if not isinstance(raw, str):
            raise RuntimeError(f"Missing candidate anchor metrics for {tag}")
        path = PurePosixPath(raw)
        if (path.parts[:2] != (tag, "points") or len(path.parts) != 4
            or f"g7-anchor-n3000-b128-s{CANDIDATE_SAMPLE_SEED}-" not in path.parts[2]
            or path.name != "metrics-g3000-r3000.json"):
            raise RuntimeError(f"Unexpected anchor metrics path for {tag}")


def _lease(allow_create: bool):
    return modal.Dict.from_name(CANDIDATE_LEASE_NAME, create_if_missing=allow_create)


def _holds_lease(current: object, run_id: str, seed: int, token: str) -> bool:
    return (isinstance(current, dict) and current.get("owner") == CANDIDATE_LEASE_OWNER
            and current.get("run_id") == run_id and current.get("seed") == seed
            and current.get("token") == token)


def _check_preflight_anchor(anchor: dict, out: Path) -> None:
    sig = anchor.get("training_signature", {})
    phase = anchor.get("signature", {})
    if (anchor.get("profile") != "candidate" or anchor.get("status") != "complete"
        or anchor.get("phase") != "evaluate" or anchor.get("training_complete") is not True
        or anchor.get("sample_counts") != {
            "generated": 100, "independent_generated": 100, "independent_reference": 100
        }
        or sig.get("seed") != 0 or sig.get("training_caps") != {
            "vae_epochs": 1, "main_epochs": 1, "nf_steps": 10, "fm_pre_epochs": 1
        }
        or sig.get("training_source_sha256") != hashlib.sha256((REMOTE / "scripts" / "run_experiment.py").read_bytes()).hexdigest()
        or sig.get("profile_sha256") != hashlib.sha256((REMOTE / "configs" / "profiles.yaml").read_bytes()).hexdigest()
        or phase.get("sample_seed") != CANDIDATE_SAMPLE_SEED or phase.get("budget") != "g7-anchor"
        or set(anchor.get("variants", {})) != {"matched", "nf", "fm"}):
        raise RuntimeError("Engineering anchor manifest does not match the fixed preflight scope")
    refs = set()
    feature_sha = "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef"
    for name, variant in anchor["variants"].items():
        point = variant.get("points", {}).get("g7-anchor", {})
        raw = point.get("metrics")
        if not isinstance(raw, str):
            raise RuntimeError(f"Missing engineering anchor metrics: {name}")
        p = PurePosixPath(raw)
        if (p.parts[:2] != (name, "points") or len(p.parts) != 4
            or not p.parts[2].startswith("g7-anchor-n100-b128-s42-")
            or p.name != "metrics-g100-r100.json"):
            raise RuntimeError(f"Unexpected engineering metrics path: {name}")
        metrics = json.loads((out / p).read_text(encoding="utf-8"))
        if (metrics.get("protocol") != "independent/inception-v3-imagenet"
            or metrics.get("extractor", {}).get("weights_sha256") != feature_sha
            or metrics.get("n_reference") != 100 or metrics.get("n_generated") != 100
            or metrics.get("evaluation_seed") != CANDIDATE_SAMPLE_SEED
            or set(metrics.get("metrics", {})) != {"fid", "mmd_squared", "precision", "recall"}
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in metrics["metrics"].values())
            or metrics.get("generated_conditioning_histogram") != {str(i): 10 for i in range(10)}
            or metrics.get("reference_conditioning_histogram") != {str(i): 10 for i in range(10)}):
            raise RuntimeError(f"Invalid or unbalanced engineering feature metrics: {name}")
        refs.add(metrics.get("reference_indices_sha256"))
        timing_path = PurePosixPath(point.get("timing", ""))
        if timing_path != p.with_name("timing.json"):
            raise RuntimeError(f"Missing paired inference timing: {name}")
        timing = json.loads((out / timing_path).read_text(encoding="utf-8"))
        if (timing.get("gpu") != "NVIDIA L4" or timing.get("main_nfe") != 60
            or timing.get("inverse_nfe") != (60 if name == "fm" else 0)):
            raise RuntimeError(f"Unexpected engineering inference conditions: {name}")
    if len(refs) != 1 or None in refs:
        raise RuntimeError("Engineering comparison used unmatched reference indices")


def _candidate_child(cmd, log, env, timeout):
    """Keep all child work in one process group and stop it at the stage cutoff."""
    with subprocess.Popen(cmd, cwd=REMOTE, env=env, stdout=log,
                          stderr=subprocess.STDOUT, start_new_session=True) as child:
        try:
            rc = child.wait(timeout=timeout)
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
        except BaseException:
            # Only the new session we started; never signal other tasks.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise


def _candidate_state(path: Path, record: dict) -> None:
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


@APP.function(
    image=image, gpu=GPU, cpu=(4.0, 4.0), memory=(16384, 16384),
    max_containers=1, retries=0, timeout=CANDIDATE_TIMEOUT_S,
    volumes={VOLUME_MOUNT.as_posix(): artifacts},
)
def candidate_gpu(run_id: str, seed: int, token: str) -> None:
    _candidate_execute(run_id, seed, token, preflight=False)


@APP.function(
    image=image, gpu=GPU, cpu=(4.0, 4.0), memory=(16384, 16384),
    max_containers=1, retries=0, timeout=CANDIDATE_PREFLIGHT_TIMEOUT_S,
    volumes={VOLUME_MOUNT.as_posix(): artifacts},
)
def candidate_preflight_gpu(run_id: str, seed: int, token: str) -> None:
    _candidate_execute(run_id, seed, token, preflight=True)


def _candidate_execute(run_id: str, seed: int, token: str, preflight: bool) -> None:
    if preflight:
        if run_id != CANDIDATE_PREFLIGHT_ID or seed != 0:
            raise ValueError("Engineering preflight has one fixed run ID and training seed")
    else:
        _validate_candidate_identity(run_id, seed)
    lease = _lease(allow_create=False)
    if not _holds_lease(lease.get(CANDIDATE_LEASE_KEY), run_id, seed, token):
        raise RuntimeError("Candidate launch has no matching authorized workspace lease")
    out = VOLUME_MOUNT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    plan = CANDIDATE_PREFLIGHT_PLAN if preflight else CANDIDATE_PLAN
    hard_timeout_s = CANDIDATE_PREFLIGHT_TIMEOUT_S if preflight else CANDIDATE_TIMEOUT_S
    active_timeout_s = CANDIDATE_PREFLIGHT_ACTIVE_S if preflight else hard_timeout_s - CANDIDATE_SHUTDOWN_RESERVE_S
    records_dir = out / "candidate-stage-stdout"
    records_dir.mkdir()
    state_path = out / "candidate-wrapper.json"
    state = {
        "profile": "candidate", "status": "running", "seed": seed, "provider": "modal",
        "requested_gpu": GPU, "cpu_request_and_limit": 4, "memory_request_and_limit_mib": 16384,
        "started_utc_epoch": time.time(), "provider_hard_timeout_s": hard_timeout_s,
        "active_timeout_s": active_timeout_s, "evidence_use": "engineering_only" if preflight else "candidate_not_verdict",
        "stages": [],
    }
    start = time.monotonic()
    deadline = start + active_timeout_s
    env = dict(os.environ, PFM_UPSTREAM="/tmp/pfm-upstream", PYTHONUNBUFFERED="1")
    completed_record_commit = False
    try:
        _candidate_state(state_path, state)
        artifacts.commit()
        with (records_dir / "setup.log").open("x", encoding="utf-8", buffering=1) as log:
            try:
                _validate_shell_script(REMOTE / "env" / "setup.sh")
                _candidate_child(["bash", "env/setup.sh"], log, dict(env, PFM_SKIP_PIP="1"),
                                 min(300, max(1, deadline - time.monotonic())))
            except Exception as exc:
                print(f"{type(exc).__name__}: {exc}", file=log)
                raise
        for index, row in enumerate(plan):
            stage, phase, budget, minutes, count = row
            stage_record = {
                "stage": stage, "phase": phase, "budget": budget, "sample_count": count if phase != "train" else 0,
                "stage_cap_seconds": minutes * 60, "status": "running",
                "log": f"candidate-stage-stdout/{index:02d}-{stage}.log",
            }
            state["stages"].append(stage_record)
            phase_start = time.monotonic()
            try:
                _candidate_state(state_path, state)
                artifacts.commit()
                remaining = min(minutes * 60 - (time.monotonic() - phase_start), deadline - time.monotonic())
                if remaining <= 0:
                    raise TimeoutError("No time remains before the authorized cutoff")
                stage_record["subprocess_timeout_s"] = remaining
                print(f"CANDIDATE {stage}: started", flush=True)
                with (out / stage_record["log"]).open("x", encoding="utf-8", buffering=1) as log:
                    _candidate_child(_candidate_command(out, seed, index, row, preflight), log, env, remaining)
                if stage == "anchor-metrics":
                    anchor = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                    if preflight:
                        _check_preflight_anchor(anchor, out)
                        anchor["evidence_use"] = "engineering_only"
                        anchor["warnings"].append("Engineering preflight: never reuse these checkpoints or scores for candidate or Table 1 evidence.")
                        _candidate_state(out / "manifest.json", anchor)
                    else:
                        _candidate_verify_anchor(
                            anchor, seed,
                            hashlib.sha256((REMOTE / "scripts" / "run_experiment.py").read_bytes()).hexdigest(),
                            hashlib.sha256((REMOTE / "configs" / "profiles.yaml").read_bytes()).hexdigest(),
                        )
                    _candidate_state(out / "candidate-anchor-manifest.json", anchor)
                stage_record["status"] = "complete"
                print(f"CANDIDATE {stage}: complete", flush=True)
            except (subprocess.TimeoutExpired, TimeoutError):
                stage_record["status"] = "stopped_time_limit"
                raise
            except Exception as exc:
                stage_record.update(status="failed", error_type=type(exc).__name__)
                raise
            finally:
                stage_record["wall_seconds"] = time.monotonic() - phase_start
                _candidate_state(state_path, state)
                artifacts.commit()
                if preflight:
                    # Force the next subprocess to see only the published volume
                    # snapshot, exercising checkpoint recovery across chunks.
                    artifacts.reload()
                    check = json.loads(state_path.read_text(encoding="utf-8"))
                    if check.get("stages", [])[-1].get("status") != "complete":
                        raise RuntimeError("Preflight stage did not survive volume commit/reload")
        state["status"] = "complete"
    except (subprocess.TimeoutExpired, TimeoutError):
        state["status"] = "stopped_time_limit"
        raise
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        state["elapsed_seconds_in_wrapper"] = time.monotonic() - start
        _candidate_state(state_path, state)
        artifacts.commit()
        completed_record_commit = True
        # Fail closed if state persistence or the process is unexpectedly lost.
        # Never clear a stale lock automatically or touch another run's lock.
        if completed_record_commit and _holds_lease(lease.get(CANDIDATE_LEASE_KEY), run_id, seed, token):
            lease.pop(CANDIDATE_LEASE_KEY)


@APP.local_entrypoint()
def candidate(run_id: str, seed: int, authorized: bool = False):
    if not authorized:
        raise RuntimeError("Require separate explicit authorization for this bounded candidate seed")
    _validate_candidate_identity(run_id, seed)
    _validate_shell_script(ROOT / "env" / "setup.sh")
    token = uuid.uuid4().hex
    lease = _lease(allow_create=True)
    if lease.put(CANDIDATE_LEASE_KEY, {
        "owner": CANDIDATE_LEASE_OWNER, "run_id": run_id, "seed": seed,
        "token": token, "created_utc_epoch": time.time(),
    }, skip_if_exists=True) is not True:
        raise RuntimeError("A candidate lease already exists; check exact app state. No GPU dispatched.")
    # On transport error, leave the lease intact: the call may have been accepted.
    # Use the CLI's --detach flag for this entrypoint so a client disconnect does
    # not stop work. A disconnected terminal is not permission to replay.
    candidate_gpu.remote(run_id, seed, token)



@APP.local_entrypoint()
def candidate_preflight(run_id: str, authorized: bool = False):
    if not authorized or run_id != CANDIDATE_PREFLIGHT_ID:
        raise RuntimeError("Require explicit approval for the single bounded engineering preflight")
    _validate_shell_script(ROOT / "env" / "setup.sh")
    token = uuid.uuid4().hex
    lease = _lease(allow_create=True)
    if lease.put(CANDIDATE_LEASE_KEY, {
        "owner": CANDIDATE_LEASE_OWNER, "run_id": run_id, "seed": 0,
        "token": token, "created_utc_epoch": time.time(),
    }, skip_if_exists=True) is not True:
        raise RuntimeError("A candidate lease already exists. No GPU dispatched.")
    candidate_preflight_gpu.remote(run_id, 0, token)
