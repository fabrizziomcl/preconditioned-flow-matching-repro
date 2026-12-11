"""Negative controls use private temporary copies of the review package."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "hub-staging/submission/reproduction"
SCRIPT = PACKAGE / "scripts/verify_staged_package.py"


class IntegrityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.package = Path(temp.name)
        shutil.copytree(PACKAGE / "evidence/table1", self.package / "evidence/table1")
        self.reference = self.package / "reference"
        shutil.copytree(ROOT / "evidence/table1", self.reference)
        for inventory in (PACKAGE / "runs").glob("*/review-inventory.json"):
            for src in [inventory, *inventory.parent.rglob("*.log")]:
                dst = self.package / src.relative_to(PACKAGE)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        self.inventory = next(self.package.glob("runs/*/review-inventory.json"))
        self.log = next(self.inventory.parent.rglob("*.log"))

    def check_failure(self, message):
        result = subprocess.run([sys.executable, str(SCRIPT), "--package", str(self.package),
                                 "--reference", str(self.reference)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn(message, result.stderr)

    def test_altered_packaged_report(self):
        (self.package / "evidence/table1/REPORT.md").write_text("changed")
        self.check_failure("SHA-256 mismatch")

    def test_altered_reference(self):
        (self.reference / "REPORT.md").write_text("changed")
        self.check_failure("Reference copy differs")

    def test_altered_inventory(self):
        self.inventory.write_text("[]")
        self.check_failure("SHA-256 mismatch")

    def test_altered_log(self):
        self.log.write_bytes(b"X" * self.log.stat().st_size)
        self.check_failure("SHA-256 mismatch")

    def test_missing_log(self):
        self.log.unlink()
        self.check_failure("Log inventory differs")

    def test_extra_log(self):
        (self.inventory.parent / "extra.log").touch()
        self.check_failure("Log inventory differs")
