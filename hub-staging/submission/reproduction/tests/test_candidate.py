import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("candidate", ROOT / "scripts/run_experiment.py")
repro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repro)


class CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "configs/profiles.yaml").read_text())

    def point(self, arm, budget):
        kind = {"matched": "none", "nf": "normalizing_flow", "fm": "flow_matching"}[arm]
        return repro.point_settings(arm, {"preconditioner": {"type": kind}}, budget,
                                    self.config["profiles"]["candidate"], self.config["inference"])

    def test_g7_anchor_vs_legacy(self):
        for arm in ("matched", "nf", "fm"):
            self.assertEqual(self.point(arm, "g7-anchor"), ("rk4", 15, 15 if arm=="fm" else 0))
            self.assertEqual(self.point(arm, "common"), ("rk4", 150, 150 if arm=="fm" else 0))

    def test_matched_sweep_counts(self):
        budgets = repro.budget_points("sweep", False, {}, self.config["inference"])
        self.assertEqual(budgets, ("total-nfe-60", "total-nfe-120", "total-nfe-240"))
        for budget in budgets:
            for arm in ("matched", "nf", "fm"):
                solver, main, inverse = self.point(arm, budget)
                self.assertEqual(solver, "rk4")
                self.assertEqual(4*(main+inverse), int(budget.rsplit("-",1)[1]))
                self.assertEqual(inverse > 0, arm == "fm")

    def test_reuse_tracks_each_stage_implementation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(repro, "ROOT", Path(tmp)):
            out = Path(tmp)
            (out / "scripts").mkdir()
            artifact = out / "result"
            artifact.write_text("result")
            for name, script in (("nf_anchor_sampling", "time_sampling.py"),
                                 ("nf_anchor_evaluation", "evaluate.py")):
                source = out / "scripts" / script
                source.write_text("first")
                row = {"stage": name, "status": "complete",
                       "inputs_sha256": {}, "stage_source_sha256": repro.stage_source_hash(name),
                       "output_sha256": repro.relative_hashes(out, (artifact,))}
                self.assertTrue(repro.verified_stage(out, [row], name, artifact))
                self.assertIsNone(repro.verified_stage(out, [dict(row, stage_source_sha256=None)], name, artifact))
                source.write_text("second")
                self.assertIsNone(repro.verified_stage(out, [row], name, artifact))

    def test_verified_marker_rejects_corrupt_or_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            inp, artifact, aux = (out / name for name in ("vae", "timing", "images"))
            for p in (inp, artifact, aux):
                p.write_text("original")
            row = {"stage": "flow", "status": "complete",
                   "inputs_sha256": repro.relative_hashes(out, (inp,)),
                   "output_sha256": repro.relative_hashes(out, (artifact, aux))}
            self.assertIsNone(repro.verified_stage(out, [], "flow", artifact, (inp,), (aux,)))
            self.assertTrue(repro.verified_stage(out, [row], "flow", artifact, (inp,), (aux,)))
            self.assertIsNone(repro.verified_stage(out, [row, dict(row, status="running")], "flow", artifact, (inp,), (aux,)))
            for p in (aux, inp):
                p.write_text("corrupt")
                self.assertIsNone(repro.verified_stage(out, [row], "flow", artifact, (inp,), (aux,)))
                p.write_text("original")


if __name__ == "__main__":
    unittest.main()
