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
        (root / "case-studies" / "model").mkdir(parents=True)
        (root / "case-studies" / "model" / "proof.md").write_text("recorded", encoding="utf-8")
        (root / "case-studies" / "model" / "README.md").write_text("case study", encoding="utf-8")
        (root / "case-studies" / "model" / "CMakeLists.txt").write_text("project(model)", encoding="utf-8")
        (root / "specs").mkdir()
        (root / "specs" / "README.md").write_text("[Example](../case-studies/model/README.md)\n", encoding="utf-8")
        registry = {"version": 1, "models": models}
        (root / "registry.yaml").write_text(json.dumps(registry), encoding="utf-8")
        return root

    @staticmethod
    def model(model_id="example", evidence="case-studies/model/proof.md"):
        return {
            "id": model_id,
            "path": "case-studies/model",
            "task": "example task",
            "contract": {"status": "documented", "evidence": ["case-studies/model/proof.md"]},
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

    def test_unregistered_case_study_is_reported(self):
        root = self.make_root([self.model()])
        (root / "case-studies" / "another-model").mkdir()
        (root / "case-studies" / "another-model" / "CMakeLists.txt").write_text("project(test)", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("unregistered case study" in error for error in errors))

    def test_project_left_at_repository_root_is_reported(self):
        root = self.make_root([self.model()])
        (root / "stray-project").mkdir()
        (root / "stray-project" / "CMakeLists.txt").write_text("project(test)", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("remains outside case-studies" in error for error in errors))

    def test_model_path_must_be_direct_child_of_case_studies(self):
        model = self.model()
        model["path"] = "case-studies/../model"
        errors = check_registry(self.make_root([model]))
        self.assertTrue(any("direct child of case-studies" in error for error in errors))

    def test_non_object_registry_is_reported(self):
        root = self.make_root([self.model()])
        (root / "registry.yaml").write_text("[]", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("top-level value must be an object" in error for error in errors))

    def test_evidence_escape_is_reported(self):
        errors = check_registry(self.make_root([self.model(evidence="../outside.md")]))
        self.assertTrue(any("escapes repository" in error for error in errors))

    def test_missing_case_study_index_is_reported(self):
        root = self.make_root([self.model()])
        (root / "specs" / "README.md").unlink()
        errors = check_registry(root)
        self.assertTrue(any("case-study index does not exist" in error for error in errors))

    def test_missing_index_entry_is_reported(self):
        root = self.make_root([self.model()])
        (root / "specs" / "README.md").write_text("# Model index\n", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("missing entry in specs/README.md" in error for error in errors))

    def test_broken_local_index_link_is_reported(self):
        root = self.make_root([self.model()])
        (root / "specs" / "README.md").write_text(
            "[Example](../case-studies/model/README.md) [Broken](../missing.md)\n", encoding="utf-8"
        )
        errors = check_registry(root)
        self.assertTrue(any("local link target does not exist" in error for error in errors))

    def test_index_link_traversal_is_reported(self):
        root = self.make_root([self.model()])
        (root / "specs" / "README.md").write_text(
            "[Example](../case-studies/model/README.md) [Outside](../../outside.md)\n", encoding="utf-8"
        )
        errors = check_registry(root)
        self.assertTrue(any("local link escapes repository" in error for error in errors))

    def test_specs_directory_is_valid_index_target(self):
        root = self.make_root([self.model()])
        (root / "case-studies" / "model" / "specs").mkdir()
        (root / "specs" / "README.md").write_text("[Example](../case-studies/model/specs/)\n", encoding="utf-8")
        self.assertEqual(check_registry(root), [])


if __name__ == "__main__":
    unittest.main()
