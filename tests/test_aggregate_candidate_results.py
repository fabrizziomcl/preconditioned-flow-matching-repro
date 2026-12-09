"""SYNTHETIC FIXTURES ONLY. These invented numbers are not model measurements."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/aggregate_candidate_results.py"
spec = importlib.util.spec_from_file_location("aggregate_repro", SCRIPT)
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def sha(label):
    return hashlib.sha256(("SYNTHETIC-FIXTURE:" + label).encode()).hexdigest()


def dump(root, path, node):
    path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(node, indent=2) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def add_stage(manifest, name, relative, digest, inputs, others=None):
    manifest["runs"].append({"stage": name, "status": "complete", "artifact": relative,
        "sha256": digest, "inputs_sha256": inputs,
        "output_sha256": {relative: digest, **(others or {})}, "wall_seconds": 42.1,
        "component_seconds_nonadditive": {"vae_latent_encoding": 3.1, "DO_NOT_COPY_THIS_PRIVATE_PATH": -5}})


def fixture(base, seed, *, end_status="complete"):
    root = base / f"pfm-candidate-fixture-s{seed}"
    stages = [
        {"stage": stage, "phase": "train" if i < 6 else "evaluate" if i == 6 else "sample",
         "budget": "sweep" if i == 7 else "g7-anchor", "sample_count": 0 if i < 6 else 3000 if i == 6 else 130,
         "status": "complete" if i < 7 or end_status == "complete" else end_status}
        for i, stage in enumerate(agg.STAGES)]
    wrapper = {"synthetic_fixture": True, "profile": "candidate", "provider": "modal", "seed": seed,
               "requested_gpu": "L4", "status": end_status, "stages": stages, "private_path": "/home/private"}
    dump(root, "candidate-wrapper.json", wrapper)
    env = {"gpu": "NVIDIA L4", "torch": "2.8.0+cu128", "torch_cuda": "12.8"}
    trainer = {"profile": "candidate", "plan_version": 2, "seed": seed, "upstream": agg.UPSTREAM,
               "variants": sorted(agg.ARMS), "training_caps": agg.CAPS,
               "training_source_sha256": agg.RUNNER, "profile_sha256": agg.CONFIG}
    sig = {"profile": "candidate", "provider": "modal", "device": "cuda", "sample_seed": 42,
           "seed": seed, "variants": list(agg.ARMS), "batch_size": 128, **agg.CAPS}
    base_manifest = {"profile": "candidate", "evidence_use": "candidate_not_verdict",
                     "upstream": agg.UPSTREAM, "provider": "modal", "training_complete": True,
                     "training_signature": trainer, "runs": [], "environment": env,
                     "training_environment": dict(env, provider="modal"),
                     "mnist_files": {name: sha(name) for name in agg.MNIST_FILES},
                     "variants": {a: {"parameters": agg.PARAMS[a], "training_complete": True,
                                      "points": {}} for a in agg.ARMS}}
    vae = {"shared/vae/best.pt": sha(f"vae-{seed}")}
    add_stage(base_manifest, "shared_vae", "shared/vae/best.pt", next(iter(vae.values())), {})
    full_deps = {}
    for a in agg.ARMS:
        arm_inputs = dict(vae)
        if a != "matched":
            pre = f"{a}/preconditioner/{'last.pt' if a=='nf' else 'best.pt'}"
            h = sha(f"{a}-pre-{seed}")
            add_stage(base_manifest, f"{a}_preconditioner", pre, h, vae)
            arm_inputs[pre] = h
        flow = f"{a}/flow/last.pt"
        h = sha(f"{a}-flow-{seed}")
        add_stage(base_manifest, f"{a}_flow", flow, h, arm_inputs.copy())
        full_deps[a] = dict(arm_inputs, **{flow: h})

    def phase_point(doc, a, budget, n):
        anchor = budget == "g7-anchor"
        sample_spec = f"{budget}-n{n}-b128-s42-aabbccdd"
        prefix = f"{a}/points/{sample_spec}"
        paths = {name: f"{prefix}/{name}" for name in ("timing.json","grid.png","images.npy","labels.npy")}
        payload = {path: sha(f"{seed}::{path}") for name, path in paths.items() if name != "timing.json"}
        total_nfe = (120 if a == "fm" else 60) if anchor else int(budget.rsplit("-", 1)[1])
        inv = (60 if anchor else 4*(total_nfe//8)) if a=="fm" else 0
        e2e = 10.0 + seed + agg.ARMS.index(a) + total_nfe/20
        time = {"gpu": "NVIDIA L4", "device": "cuda", "num_samples": n, "batch_size": 128,
                "seed": 42, "warmups": 2, "end_to_end_repeats": 5, "main_solver": "rk4",
                "main_steps": (total_nfe-inv)//4, "main_nfe": total_nfe-inv, "inverse_nfe": inv,
                "inverse_steps": inv//4, "total_nfe": total_nfe,
                "inverse_solver": "rk4" if a=="fm" else None,
                "inverse_kind": {"matched":"none","nf":"normalizing_flow","fm":"flow_matching"}[a],
                "main_ms": 10.1, "inverse_ms": 0.0 if a=="matched" else 2.5, "decode_ms": 1.3,
                "end_to_end_ms": e2e, "end_to_end_ms_raw": [e2e + d for d in (-2,-1,0,1,2)],
                "samples_per_second": 128000/e2e}
        th = dump(root, paths["timing.json"], time)
        add_stage(doc, f"{a}_{sample_spec}_sampling", paths["timing.json"], th, full_deps[a], payload)
        point = {"timing": paths["timing.json"], "grid": paths["grid.png"], "total_nfe": total_nfe,
                 "sampling_spec": sample_spec, "timing_provider": "modal"}
        doc["variants"][a]["points"][budget] = point
        if anchor:
            rank = agg.ARMS.index(a)
            digit_counts = {str(i):300 for i in range(10)}
            metrics = {"protocol":"independent/inception-v3-imagenet","paper_protocol":False,
                       "extractor":{"dimensions":2048,"weights_sha256":agg.WEIGHTS,"weights":"IMAGENET1K_V1"},
                       "reference_split":"torchvision MNIST test", "n_reference":3000,"n_generated":3000,
                       "evaluation_seed":42,"generated_selection":"balanced by conditioning label",
                       "reference_selection":"balanced by digit",
                       "generated_conditioning_histogram":digit_counts,"reference_conditioning_histogram":digit_counts,
                       "reference_pixels_sha256":sha("reference pixels"),"reference_indices_sha256":sha("ref idx"),
                       "generated_pixels_sha256":sha(f"fixture generated pixels {a}/{seed}"),
                       "generated_indices_sha256":sha("generated idx"),
                       "fid_settings":{"covariance_ddof":1,"precision":"float64","finite_sample_correction":False},
                       "mmd_settings":{"kernel":"single Gaussian RBF","reported_scaling":1,"bandwidth_sigma":2.5,
                                       "estimator":"unbiased MMD-squared U statistic (can be negative)"},
                       "pr_settings":{"k":3,"method":"Kynkäänniemi et al. (2019)",
                                      "radii":"exact Euclidean kNN, excluding self"},
                       "metrics":{"fid":20-rank*(seed+1),"mmd_squared":0.20-rank*0.01,
                                  "precision":0.3+0.1*rank,"recall":0.4+0.05*rank}}
            mp = f"{prefix}/metrics-g3000-r3000.json"
            mh = dump(root, mp, metrics)
            point["metrics"] = mp
            add_stage(doc, f"{a}_{sample_spec}_g3000-r3000_evaluation", mp, mh,
                      {paths[name]:payload[paths[name]] for name in ("images.npy","labels.npy")})

    def manifest(templ, status, phase, budget, n):
        clone = copy.deepcopy(templ)
        clone.update(status=status, phase=phase, signature=dict(sig, phase=phase, budget=budget,
            num_samples=n, eval_samples=n, reference_samples=n), sample_counts={
                "generated":n,"independent_generated":n,"independent_reference":n})
        return clone
    anchor = manifest(base_manifest, "complete", "evaluate", "g7-anchor", 3000)
    for a in agg.ARMS:
        phase_point(anchor, a, "g7-anchor", 3000)
    dump(root, "candidate-anchor-manifest.json", anchor)
    if end_status=="complete":
        final = manifest(anchor, "sampled", "sample", "sweep", 130)
        for budget in agg.BUDGETS:
            for a in agg.ARMS:
                phase_point(final, a, f"total-nfe-{budget}", 130)
        dump(root, "manifest.json", final)
    return root


def with_recovery(root, *, resumed):
    lineage = {
        "source_run": agg.ORIGINAL_S0, "source_training_runner_sha256": agg.RUNNER,
        "source_checkpoint_sha256": dict(agg.ORIGINAL_S0_CHECKPOINTS, **{"metrics.csv": sha("training history")}),
        "from_epoch": 46, "best_epoch": 46,
        "original_vae_elapsed_seconds_including_replay": agg.ORIGINAL_S0_VAE_SECONDS,
    }
    if resumed:
        dest = root.parent / agg.APPROVED_RESUME_S0
        root.rename(dest)
        root = dest
        path = "candidate-wrapper.json"
        wrapper = json.loads((root/path).read_text())
        wrapper["recovery"] = {
            "source_run": agg.ORIGINAL_S0,
            "prior_vae_wall_seconds": agg.ORIGINAL_S0_VAE_SECONDS,
        }
        dump(root, path, wrapper)
    for path in ("candidate-anchor-manifest.json", "manifest.json"):
        data = json.loads((root/path).read_text())
        data["training_signature"]["training_source_sha256"] = agg.RECOVERY_RUNNER
        if resumed:
            data["recovery_lineage"] = lineage
            data["runs"][0]["recovery_lineage"] = lineage
        dump(root, path, data)
    return root


class CandidateAggregateTest(unittest.TestCase):
    def test_pair_strict_and_conspicuous_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            roots = [fixture(workspace, s) for s in agg.SEEDS]
            result, valid = agg.aggregate(reversed(roots), synthetic=True)
            self.assertTrue(valid, result["attempts"])
            self.assertEqual(result["status"], "synthetic_fixture")
            self.assertFalse(result["scope_complete_verified"])
            self.assertEqual(result["paired_seed_deltas"], {})
            self.assertEqual(result["synthetic_pair_exercise"]["nf"]["metrics"]["fid"]["mean"], -1.5)
            self.assertEqual(result["synthetic_pair_exercise"]["fm"]["metrics"]["fid"]["observed_range"], [-4,-2])
            self.assertTrue(all(set(run["timing_only_sweep"]) == {"60", "120", "240"} for run in result["candidate_runs"]))
            self.assertNotIn("DO_NOT_COPY", json.dumps(result))
            self.assertNotIn("/home/private", json.dumps(result))
            self.assertNotIn("quality", json.dumps(result["candidate_runs"][0]["timing_only_sweep"]))
            self.assertIn("SYNTHETIC TEST FIXTURE", agg.markdown(result))
            ordinary, accepted = agg.aggregate(roots)
            self.assertFalse(accepted)
            self.assertEqual(ordinary["attempts"][0]["reason"], "synthetic-fixture-mode-mismatch")

    def test_tampered_artifact_rejected_but_preliminary_anchor_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roots = [fixture(root, s) for s in agg.SEEDS]
            latest = json.loads((roots[1]/"manifest.json").read_text())
            path = roots[1]/latest["variants"]["fm"]["points"]["total-nfe-60"]["timing"]
            with path.open("ab") as f:
                f.write(b"\n")
            result, ok = agg.aggregate(roots, preliminary=True, synthetic=True)
            self.assertFalse(ok)
            self.assertEqual(result["attempts"][1]["reason"], "sampling-marker-or-timing-hash-mismatch")
            self.assertEqual(result["candidate_runs"][1]["classification"], "synthetic_fixture_preliminary")
            self.assertEqual(result["candidate_runs"][1]["timing_only_sweep"], {})
            self.assertEqual(result["paired_seed_deltas"], {})
            self.assertEqual(result["synthetic_pair_exercise"], {})

    def test_incomplete_wrapper_strict_cli_exit_and_opt_in_preliminary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = fixture(root, 0, end_status="stopped_time_limit")
            diag = root/"DIAGNOSTIC-SYNTHETIC-FIXTURE"
            diag.mkdir()
            dump(diag, "manifest.json", {"profile":"smoke","status":"complete","metrics":{"fid":999}})
            args = [sys.executable, "-B", str(SCRIPT), "--candidate", str(candidate),
                    "--diagnostic", str(diag), "--synthetic-fixtures", "--output-dir", str(root/"output")]
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
            data = json.loads((root/"output/results.json").read_text())
            self.assertEqual(data["candidate_runs"], [])
            self.assertEqual(data["engineering_diagnostics"][0]["classification"], "engineering_only")
            self.assertNotIn('999', json.dumps(data))
            self.assertEqual(subprocess.run(args+["--allow-preliminary"], capture_output=True).returncode, 0)
            data = json.loads((root/"output/results.json").read_text())
            self.assertEqual(data["candidate_runs"][0]["classification"], "synthetic_fixture_preliminary")
            self.assertEqual(data["paired_seed_deltas"], {})

    def test_duplicate_or_extra_seeds_do_not_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zero, one = (fixture(root, s) for s in agg.SEEDS)
            self.assertFalse(agg.aggregate([zero,zero], synthetic=True)[1])
            self.assertFalse(agg.aggregate([zero,one,one], synthetic=True)[1])

    def test_approved_recovery_pair_preserves_cost_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zero, one = (with_recovery(fixture(root,s), resumed=s==0) for s in agg.SEEDS)
            output = root / "out"
            args = [sys.executable, "-B", str(SCRIPT), "--candidate", str(zero), "--candidate", str(one),
                    "--synthetic-fixtures", "--output-dir", str(output)]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output/"results.json").read_text())
            recovered, fresh = report["candidate_runs"]
            self.assertEqual(recovered["training_runner_sha256"], agg.RECOVERY_RUNNER)
            self.assertEqual(recovered["recovery_lineage"]["original_app_posted_gross_usd"], 1.32921594)
            self.assertNotIn("recovery_lineage", fresh)
            vae = recovered["training_cost_by_stage"]["vae"]
            self.assertEqual(vae["wall_seconds"], 42.1)
            self.assertAlmostEqual(vae["combined_wall_seconds_including_replay"], 4477.054698295)
            self.assertEqual(recovered["anchor"]["matched"]["timing"]["end_to_end_ms"], 13)
            self.assertIn("US$1.329216 gross", (output/"REPORT.md").read_text())
            self.assertIn("SYNTHETIC TEST FIXTURE", (output/"REPORT.md").read_text())

    def test_recovery_rejects_unpinned_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            zero = with_recovery(fixture(Path(tmp),0), resumed=True)
            path = "candidate-anchor-manifest.json"
            data = json.loads((zero/path).read_text())
            data["recovery_lineage"]["source_checkpoint_sha256"]["last.pt"] = sha("tampered")
            data["runs"][0]["recovery_lineage"] = data["recovery_lineage"]
            dump(zero, path, data)
            report, valid = agg.aggregate([zero], preliminary=True, synthetic=True)
            self.assertFalse(valid)
            self.assertEqual(report["attempts"][0]["reason"], "recovery-checkpoint-or-log-digest-mismatch")
            self.assertEqual(report["candidate_runs"], [])

    def test_recovery_rejects_conflicting_or_missing_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            zero = with_recovery(fixture(Path(tmp),0), resumed=True)
            path = "manifest.json"
            data = json.loads((zero/path).read_text())
            data["recovery_lineage"]["from_epoch"] = 47
            dump(zero, path, data)
            report, valid = agg.aggregate([zero], preliminary=True, synthetic=True)
            self.assertFalse(valid)
            self.assertEqual(report["attempts"][0]["reason"], "anchor-and-sweep-runner-or-lineage-disagrees")
            self.assertEqual(report["candidate_runs"][0]["classification"], "synthetic_fixture_preliminary")
            path = "candidate-wrapper.json"
            wrapper = json.loads((zero/path).read_text())
            del wrapper["recovery"]
            dump(zero, path, wrapper)
            report, valid = agg.aggregate([zero], preliminary=True, synthetic=True)
            self.assertEqual(report["attempts"][0]["reason"], "invalid-recovery-lineage-scope")
            self.assertEqual(report["candidate_runs"], [])

    def test_unknown_or_mixed_runner_hashes_are_not_complete_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zero, one = with_recovery(fixture(root,0), resumed=True), fixture(root,1)
            report, valid = agg.aggregate([zero,one], synthetic=True)
            self.assertFalse(valid)
            self.assertEqual(report["attempts"][-1]["reason"], "two-seed-provenance-mismatch")
            path = "candidate-anchor-manifest.json"
            data = json.loads((zero/path).read_text())
            data["training_signature"]["training_source_sha256"] = sha("not a recognized runner")
            dump(zero, path, data)
            report, valid = agg.aggregate([zero,one], synthetic=True)
            self.assertFalse(valid)
            self.assertEqual(report["attempts"][0]["reason"], "training-signature-or-source-mismatch")


if __name__ == "__main__":
    unittest.main()
