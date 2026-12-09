import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

BASE = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, BASE / name / "app.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


class EvidenceTest(unittest.TestCase):
    def test_reference_and_missing(self):
        app = module("explainer")
        self.assertEqual(len(app.PAPER), 6)
        self.assertEqual(app.PAPER[1][1], "3.37M")
        with TemporaryDirectory() as tmp:
            self.assertEqual(app.show_run("../nothere", "fm", "FID", root=Path(tmp)),
                             ("No run evidence is staged yet.", None, [], [], ""))

    def test_fixture_staging(self):
        app = module("explainer")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "synthetic-test"
            p = run / "nf" / "samples"
            p.mkdir(parents=True)
            (run / "manifest.json").write_text(json.dumps(
                {"status": "complete", "profile": "smoke",
                 "variants": {"nf": {"parameters": 3370000}}}))
            (p / "grid.png").touch()
            (p / "timing.json").write_text('{"end_to_end_ms":350,"gpu":"fixture"}')
            (p / "metrics.json").write_text('{"metrics":{"fid":1,"recall":0.2}}')
            result = app.show_run("synthetic-test", "nf", "FID", root=root)
            self.assertIn("Do not use", result[0])
            self.assertEqual(Path(result[1]).name, "grid.png")
            self.assertEqual(result[2][0][1:3], [3370000, 1])
            self.assertEqual(len(result[3]), 1)
            self.assertIn("350 ms", result[4])

    def test_manifest_budget_and_mismatch(self):
        app = module("explainer")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "native"
            run.mkdir()
            variants = {}
            for key, gpu in (("nf", "GPU 1"), ("fm", "GPU 2")):
                d = run / key / "samples_native"
                d.mkdir(parents=True)
                files = {"timing": d / "timing.json", "metrics": d / "metrics.json",
                         "grid": d / "grid.png"}
                files["timing"].write_text(json.dumps(
                    {"end_to_end_ms": 3, "gpu": gpu, "batch_size": 64}))
                files["metrics"].write_text('{"metrics":{"mmd_squared":-0.002}}')
                files["grid"].touch()
                variants[key] = {"parameters": 3370000, "points": {"native": {
                    k: str(v.relative_to(run)) for k, v in files.items()}}}
            (run / "manifest.json").write_text(json.dumps(
                {"profile": "full", "status": "complete", "variants": variants}))
            self.assertFalse(app.show_run("native", "nf", "MMD²", "common", root)[2])
            result = app.show_run("native", "fm", "MMD²", "native", root)
            self.assertEqual(result[2][0][3], -0.002)
            self.assertIn("Chart withheld", result[4])

    def test_submission_does_not_claim_evidence(self):
        app = module("submission")
        item = app.evidence()
        self.assertIsNone(item["verdict"])
        self.assertTrue(all(row[1] == "Pending" for row in app.plot_readiness(item)))


if __name__ == "__main__":
    unittest.main()
