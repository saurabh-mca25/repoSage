"""Unit tests for production file selection and corpus caps (no network)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.repo_loader import _score_path, load_repo_documents  # noqa: E402


class ScorePathTests(unittest.TestCase):
    def test_code_beats_readme_and_config(self):
        self.assertGreater(
            _score_path("src/core.py", ".py"),
            _score_path("README.md", ".md"),
        )
        self.assertGreater(
            _score_path("src/core.py", ".py"),
            _score_path("pyproject.toml", ".toml"),
        )

    def test_tests_are_demoted_below_src_code(self):
        self.assertGreater(
            _score_path("src/core.py", ".py"),
            _score_path("tests/test_core.py", ".py"),
        )


class LoadRepoDocumentsTests(unittest.TestCase):
    def _write(self, root: Path, rel: str, content: str):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_prioritize_selects_code_and_keeps_one_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "README.md", "# Demo\n\nA demo repo with enough text.")
            self._write(root, "docs/guide.md", "# Guide\n\n" + "docs " * 50)
            self._write(root, "pyproject.toml", "[project]\nname = 'demo'\n")
            self._write(root, "src/core.py", "def core():\n    return 1\n" * 20)
            self._write(
                root,
                "tests/test_core.py",
                "def test_core():\n    assert True\n" * 20,
            )

            docs = load_repo_documents(
                str(root),
                max_files=2,
                max_chars_per_file=10_000,
                max_total_chars=100_000,
                prioritize=True,
            )

            sources = {d.metadata["source"] for d in docs}
            self.assertIn("src/core.py", sources)
            self.assertIn("README.md", sources)
            self.assertNotIn("tests/test_core.py", sources)

    def test_walk_order_mode_respects_cap_without_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                self._write(root, f"src/file_{i}.py", f"def f{i}():\n    return {i}\n")

            docs = load_repo_documents(
                str(root),
                max_files=3,
                max_chars_per_file=10_000,
                max_total_chars=100_000,
                prioritize=False,
            )

            self.assertEqual(len(docs), 3)

    def test_equal_scores_prefer_larger_file_then_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Same score/depth: the larger core module wins the single slot.
            self._write(root, "src/small.py", "x = 1\n" * 5)
            self._write(root, "src/large.py", "x = 1\n" * 50)

            docs = load_repo_documents(
                str(root),
                max_files=1,
                max_chars_per_file=10_000,
                max_total_chars=100_000,
                prioritize=True,
            )
            self.assertEqual(docs[0].metadata["source"], "src/large.py")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Same score and size: path breaks the tie deterministically.
            self._write(root, "src/beta.py", "x = 1\n" * 20)
            self._write(root, "src/alpha.py", "x = 1\n" * 20)

            docs = load_repo_documents(
                str(root),
                max_files=1,
                max_chars_per_file=10_000,
                max_total_chars=100_000,
                prioritize=True,
            )
            self.assertEqual(docs[0].metadata["source"], "src/alpha.py")

    def test_per_file_cap_truncates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "src/big.py", "x = 1\n" * 1000)

            docs = load_repo_documents(
                str(root),
                max_files=1,
                max_chars_per_file=100,
                max_total_chars=100_000,
                prioritize=True,
            )

            self.assertEqual(len(docs), 1)
            self.assertTrue(docs[0].page_content.endswith("[truncated]"))
            self.assertLessEqual(len(docs[0].page_content), 100 + len("\n... [truncated]"))


if __name__ == "__main__":
    unittest.main()
