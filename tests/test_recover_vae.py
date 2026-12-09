"""No Modal, credentials, original weights or GPU are needed for these tests."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recover_vae import ORIGINAL_RUN, ORIGINAL_RUNNER_SHA, restore_before_vae, sha


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.original = root / ORIGINAL_RUN
        self.out = root / "pfm-candidate-recovery-s0"
        self.source = self.original / "shared" / "vae"
        self.source.mkdir(parents=True)
        self.config = {"experiment": "mnist", "vae": {"epochs": 100, "save_every": 10}}
        self.manifest = {
            "training_signature": {"seed": 0, "training_source_sha256": "new", "profile": "candidate"},
            "provider": "modal", "upstream": "pin",
            "environment": {"gpu": "NVIDIA L4", "torch": "2.8", "torch_cuda": "12", "torch_num_threads": 4},
            "mnist_files": {"file": "hash"},
        }
        old = {**self.manifest, "training_signature": {
            **self.manifest["training_signature"], "training_source_sha256": ORIGINAL_RUNNER_SHA}}
        (self.original / "manifest.json").write_text(json.dumps(old))
        (self.original / "candidate-wrapper.json").write_text(json.dumps({
            "seed": 0, "profile": "candidate", "provider": "modal", "requested_gpu": "L4",
            "status": "running", "stages": [{"stage": "vae", "status": "running", "wall_seconds": 4440}],
        }))
        (self.source / "metrics.csv").write_text("epochs,loss\n30,1.0\n46,0.9\n47,1.1\n")
        for name, epoch in [("best.pt", 46), ("last.pt", 46)]:
            (self.source / name).write_text(json.dumps({
                "index": epoch, "experiment": "mnist", "stage": "vae", "seed": 0, "world_size": 1,
                "device_type": "cuda", "dependencies": {}, "settings": self.config["vae"], "best": 0.9,
                "model": {}, "optimizer": {}, "scheduler": {}, "scaler": {}, "ema": None,
                "rng": [{"python": 1, "cpu": 2, "cuda": 3, "loader": 4}],
            }))

    def load(self, path, **kwargs):
        self.assertEqual(kwargs, {"weights_only": True, "map_location": "cpu", "mmap": True})
        return json.loads(path.read_text())

    def run_recovery(self):
        with patch("recover_vae.ORIGINAL_CHECKPOINT_HASHES", {name: sha(self.source / name) for name in ("last.pt", "best.pt")}):
            return restore_before_vae(self.out, self.original, self.manifest, self.config, self)

    def test_copy_and_explicit_lineage(self):
        original_last = sha(self.source / "last.pt")
        report = self.run_recovery()
        self.assertEqual(report["from_epoch"], 46)
        self.assertEqual(report["best_epoch"], 46)
        self.assertEqual(report["original_vae_elapsed_seconds_including_replay"], 4440)
        self.assertEqual(report["source_checkpoint_sha256"]["last.pt"], original_last)
        self.assertEqual(sha(self.source / "last.pt"), original_last)
        self.assertEqual(sha(self.out / "shared" / "vae" / "last.pt"), original_last)
        with self.assertRaisesRegex(RuntimeError, "must not exist"):
            self.run_recovery()

    def test_source_digest_mismatch_rejected_before_deserialization(self):
        with patch("recover_vae.ORIGINAL_CHECKPOINT_HASHES", {"last.pt": "wrong"}):
            with self.assertRaisesRegex(RuntimeError, "independently verified hash"):
                restore_before_vae(self.out, self.original, self.manifest, self.config, self)
        self.assertFalse(self.out.exists())

    def test_incomplete_rng_rejected_without_copy(self):
        last = self.source / "last.pt"
        state = json.loads(last.read_text())
        del state["rng"][0]["cuda"]
        last.write_text(json.dumps(state))
        with self.assertRaisesRegex(RuntimeError, "incomplete RNG"):
            self.run_recovery()
        self.assertFalse(self.out.exists())

    def test_mnist_hash_drift_rejected(self):
        self.manifest["mnist_files"] = {"file": "mismatch"}
        with self.assertRaisesRegex(RuntimeError, "training data checksums"):
            self.run_recovery()
        self.assertFalse(self.out.exists())

    def test_best_last_inconsistency_rejected(self):
        best = self.source / "best.pt"
        s = json.loads(best.read_text())
        s["best"] = 0.7
        best.write_text(json.dumps(s))
        with self.assertRaisesRegex(RuntimeError, "inconsistent best/last"):
            self.run_recovery()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
