import json
from pathlib import Path
import shutil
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
        (root / "case-studies" / "model" / "specs").mkdir()
        (root / "case-studies" / "model" / "specs" / "contract.md").write_text(
            "# Contract\n\nThe model accepts one RGB image.\n", encoding="utf-8"
        )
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

    def test_missing_specs_directory_is_reported(self):
        root = self.make_root([self.model()])
        (root / "case-studies" / "model" / "specs" / "contract.md").unlink()
        (root / "case-studies" / "model" / "specs").rmdir()
        errors = check_registry(root)
        self.assertTrue(any("specs/ directory does not exist" in error for error in errors))

    def test_readme_only_specs_directory_is_reported(self):
        root = self.make_root([self.model()])
        specs_dir = root / "case-studies" / "model" / "specs"
        (specs_dir / "contract.md").unlink()
        (specs_dir / "README.md").write_text("# Index\n", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("non-README Markdown file with content beyond headings" in error for error in errors))

    def test_empty_specification_is_reported(self):
        root = self.make_root([self.model()])
        (root / "case-studies" / "model" / "specs" / "contract.md").write_text("# Empty\n  \n", encoding="utf-8")
        errors = check_registry(root)
        self.assertTrue(any("non-README Markdown file with content beyond headings" in error for error in errors))

    def test_substantive_specification_passes(self):
        root = self.make_root([self.model()])
        self.assertEqual(check_registry(root), [])

    def test_specs_symlink_escape_is_reported(self):
        root = self.make_root([self.model()])
        specs_dir = root / "case-studies" / "model" / "specs"
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside)
        (specs_dir / "contract.md").unlink()
        specs_dir.rmdir()
        specs_dir.symlink_to(outside, target_is_directory=True)
        errors = check_registry(root)
        self.assertTrue(any("specs/ directory escapes project directory" in error for error in errors))

    def test_specs_symlink_to_sibling_project_is_reported(self):
        root = self.make_root([self.model()])
        sibling = root / "case-studies" / "other" / "specs"
        sibling.mkdir(parents=True)
        (sibling / "contract.md").write_text("# Contract\n\nSibling content.\n", encoding="utf-8")
        specs_dir = root / "case-studies" / "model" / "specs"
        (specs_dir / "contract.md").unlink()
        specs_dir.rmdir()
        specs_dir.symlink_to(sibling, target_is_directory=True)
        errors = check_registry(root)
        self.assertTrue(any("specs/ directory escapes project directory" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
