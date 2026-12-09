"""Staged Modal launcher. Never run without explicit authorization for resource use."""
import os
import re
import shutil
import tempfile
import subprocess
import sys
import time
from pathlib import Path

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
