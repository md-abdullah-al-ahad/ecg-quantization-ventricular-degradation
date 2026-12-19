"""Prevent a mutually consistent old C/fixture pair validating a new model."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from export_firmware_test_data import ARTIFACT_NAMES, MANIFEST_NAME, check_provenance, sha256


class FirmwareProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.checkpoint = self.directory / "checkpoint.pth"
        self.dataset = self.directory / "dataset.npz"
        self.checkpoint.write_bytes(b"original model")
        self.dataset.write_bytes(b"original held-out data")
        for name in ARTIFACT_NAMES:
            (self.directory / name).write_bytes(b"consistent original export")
        manifest = {
            "checkpoint_sha256": sha256(self.checkpoint),
            "dataset_sha256": sha256(self.dataset),
            "artifact_sha256": {name: sha256(self.directory / name) for name in ARTIFACT_NAMES},
        }
        (self.directory / MANIFEST_NAME).write_text(json.dumps(manifest))

    def test_changed_checkpoint_rejects_consistent_old_artifact_pair(self):
        check_provenance(self.directory, self.checkpoint, self.dataset)
        self.checkpoint.write_bytes(b"newly trained model")
        with self.assertRaisesRegex(ValueError, "Stale checkpoint"):
            check_provenance(self.directory, self.checkpoint, self.dataset)

    def test_replaced_reference_fixture_is_rejected(self):
        (self.directory / "test_suite_data.bin").write_bytes(b"references from another model")
        with self.assertRaisesRegex(ValueError, "Artifact hash mismatch: test_suite_data.bin"):
            check_provenance(self.directory, self.checkpoint, self.dataset)

    def test_changed_dataset_is_rejected(self):
        self.dataset.write_bytes(b"different held-out data")
        with self.assertRaisesRegex(ValueError, "Stale dataset"):
            check_provenance(self.directory, self.checkpoint, self.dataset)


if __name__ == "__main__":
    unittest.main()
