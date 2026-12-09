import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/evaluate.py"
spec = importlib.util.spec_from_file_location("repro_evaluate", SCRIPT)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


class IndependentMetricsTest(unittest.TestCase):
    def test_fid_against_scipy_matrix_sqrt(self):
        rng = np.random.default_rng(100)
        x, y = rng.normal(size=(73, 9)), rng.normal(0.5, 2.0, size=(67, 9))
        c, d = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
        scipy = np.square(x.mean(0) - y.mean(0)).sum() + np.trace(c + d - 2 * sqrtm(c @ d)).real
        self.assertAlmostEqual(metrics.frechet(x, y), float(scipy), places=10)
        self.assertAlmostEqual(metrics.frechet(x, x), 0.0, places=8)

    def test_fid_rank_deficient_known_shift(self):
        rng = np.random.default_rng(101)
        x = rng.normal(size=(9, 30))
        y = x + 2
        self.assertAlmostEqual(metrics.frechet(x, y), 120.0, places=8)
        self.assertAlmostEqual(metrics.frechet(x, x), 0.0, places=8)

    def test_mmd_against_explicit_kernel_sum(self):
        rng = np.random.default_rng(102)
        x, y = rng.normal(size=(51, 3)), rng.normal(0.5, 1.0, size=(29, 3))
        sigma = metrics.rbf_bandwidth(x, 11)
        self.assertEqual(sigma, metrics.rbf_bandwidth(x, 11))
        xx, yy, xy = (np.exp(-cdist(a, b, 'sqeuclidean')/(2*sigma*sigma))
                      for a,b in ((x,x), (y,y), (x,y)))
        expected = ((xx.sum()-len(x))/(len(x)*(len(x)-1)) +
                    (yy.sum()-len(y))/(len(y)*(len(y)-1)) - 2*xy.mean())
        self.assertAlmostEqual(metrics.mmd_squared(x, y, sigma, chunk=7), expected, places=13)
        self.assertLess(metrics.mmd_squared(x, x, sigma, chunk=8), 0.0)

    def test_pr_against_naive_knn(self):
        rng = np.random.default_rng(103)
        x, y = rng.normal(size=(27, 2)), rng.normal(1.8, 1.3, size=(31, 2))
        xx, yy, xy = (cdist(a, b) for a,b in ((x,x), (y,y), (x,y)))
        np.fill_diagonal(xx, np.inf)
        np.fill_diagonal(yy, np.inf)
        rx, ry = np.sort(xx, axis=1)[:, 2], np.sort(yy, axis=1)[:, 2]
        expected = ((xy <= rx[:, None]).any(0).mean(), (xy <= ry[None, :]).any(1).mean())
        self.assertEqual(metrics.improved_pr(x, y, k=3, chunk=8), expected)
        self.assertEqual(metrics.improved_pr(x, x, k=3, chunk=8), (1.0, 1.0))
        self.assertEqual(metrics.improved_pr(x, x + 100, k=3, chunk=8), (0.0, 0.0))

    def test_executable_smoke_on_synthetic_images(self):
        rng = np.random.default_rng(104)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for side in ("real", "generated"):
                np.save(tmp / f"{side}.npy", rng.integers(0, 256, (40, 28, 28), dtype=np.uint8))
            np.save(tmp / "labels.npy", np.tile(np.arange(10), 4))
            dest = tmp / "metrics.json"
            subprocess.run([
                sys.executable, str(SCRIPT), "--images", str(tmp / "generated.npy"),
                "--reference", str(tmp / "real.npy"), "--output", str(dest), "--samples", "30",
                "--reference-labels", str(tmp / "labels.npy"), "--labels", str(tmp / "labels.npy"),
                "--smoke", "--chunk", "5", "--reference-samples", "20",
            ], check=True, capture_output=True, text=True)
            data = json.loads(dest.read_text())
            self.assertEqual(data["protocol"], "smoke/independent-dct")
            self.assertFalse(data["paper_protocol"])
            self.assertEqual(data["generated_conditioning_histogram"], {str(k): 3 for k in range(10)})
            self.assertEqual(data["reference_conditioning_histogram"], {str(k): 2 for k in range(10)})
            self.assertEqual(data["extractor"]["dimensions"], 49)
            self.assertEqual(data["n_generated"], 30)
            self.assertEqual(data["n_reference"], 20)
            self.assertEqual(set(data["metrics"]), {"fid","mmd_squared","precision","recall"})
            self.assertTrue(all(np.isfinite(list(data["metrics"].values()))))
            self.assertNotEqual(data["reference_pixels_sha256"], data["generated_pixels_sha256"])


    def test_paired_multi_seed_aggregation_and_protocol_guard(self):
        spec = importlib.util.spec_from_file_location("summary", REPO / "scripts/metric_summary.py")
        summary = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summary)
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            fields = ("protocol", "n_reference", "n_generated", "reference_split",
                      "reference_pixels_sha256", "extractor", "fid_settings", "mmd_settings",
                      "pr_settings", "generated_selection", "generated_conditioning_histogram")
            meta = {key: "fixture" for key in fields}
            for seed in (0, 1):
                run = Path(tmp) / str(seed)
                run.mkdir()
                runs.append(run)
                variant_records = {}
                for variant, value in (("matched", 3.0 + seed), ("nf", 2.0 - seed)):
                    filename = f"{variant}.json"
                    (run / filename).write_text(json.dumps(dict(meta, metrics={"fid": value})))
                    variant_records[variant] = {"points": {"common": {"metrics": filename}}}
                (run / "manifest.json").write_text(json.dumps({
                    "upstream": "hash", "profile": "full", "status": "complete", "provider": "local",
                    "signature": {"seed": seed}, "variants": variant_records, "environment": {"gpu": None},
                }))
            report = summary.aggregate(runs)
            self.assertEqual(report["paired_vs_matched"]["common"]["nf"]["metrics"]["fid"]["mean"], -2.0)
            self.assertEqual(report["estimates"]["common"]["matched"]["seeds"], [0, 1])
            (runs[1] / "nf.json").write_text(json.dumps(dict(meta, n_reference=123, metrics={"fid": 1})))
            with self.assertRaisesRegex(ValueError, "inconsistent evaluation"):
                summary.aggregate(runs)


if __name__ == "__main__":
    unittest.main()
