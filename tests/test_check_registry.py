import json
from pathlib import Path
import tempfile
import unittest

from scripts.check_registry import check_registry


class RegistryCheckTests(unittest.TestCase):
    def make_root(self, models):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "model").mkdir()
        (root / "model" / "proof.md").write_text("recorded", encoding="utf-8")
        (root / "model" / "CMakeLists.txt").write_text("project(model)", encoding="utf-8")
        registry = {"version": 1, "models": models}
        (root / "registry.yaml").write_text(json.dumps(registry), encoding="utf-8")
        return root

    @staticmethod
    def model(model_id="example", evidence="model/proof.md"):
        return {
            "id": model_id,
            "path": "model",
            "task": "example task",
            "contract": {"status": "documented", "evidence": ["model/proof.md"]},
            "correctness": {"status": "recorded", "evidence": [evidence]},
            "performance": {"status": "not-recorded", "evidence": []},
            "integration": {"status": "not-assessed", "evidence": []},
        }

    def test_valid_links_and_explicit_empty_statuses_pass(self):
        self.assertEqual(check_registry(self.make_root([self.model()])), [])

    def test_missing_evidence_is_reported(self):
        errors = check_registry(self.make_root([self.model(evidence="model/missing.md")]))
        self.assertTrue(any("evidence file does not exist" in error for error in errors))

    def test_duplicate_model_id_is_reported(self):
        errors = check_registry(self.make_root([self.model(), self.model()]))
        self.assertTrue(any("duplicate id" in error for error in errors))

    def test_unregistered_model_directory_is_reported(self):
        root = self.make_root([self.model()])
        (root / "another-model").mkdir()
        (root / "another-model" / "CMakeLists.txt").write_text("project(test)", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("unregistered model directory" in error for error in errors))

    def test_non_object_registry_is_reported(self):
        root = self.make_root([self.model()])
        (root / "registry.yaml").write_text("[]", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("top-level value must be an object" in error for error in errors))

    def test_evidence_escape_is_reported(self):
        errors = check_registry(self.make_root([self.model(evidence="../outside.md")]))
        self.assertTrue(any("escapes repository" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
