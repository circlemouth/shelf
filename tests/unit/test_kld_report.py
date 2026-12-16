import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/quality"))
from kld_vs_bf16 import result_metadata, source_revision


class ReportTests(unittest.TestCase):
    def test_revision_in_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / ".shelf-revision"
            with patch("subprocess.check_output", side_effect=AssertionError("not a checkout")):
                self.assertIsNone(source_revision(root))
                marker.write_text("$Format:%H$" + "\n")
                self.assertIsNone(source_revision(root))
                marker.write_text("a" * 40 + "\n")
                self.assertEqual(source_revision(root), "a" * 40)
                marker.write_bytes(b"\xff")
                self.assertIsNone(source_revision(root))

    def test_revision_in_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".git").touch()
            (root / ".shelf-revision").write_text("a" * 40)
            with patch("subprocess.check_output", return_value="b" * 40 + "\n"):
                self.assertEqual(source_revision(root), "b" * 40)
            with patch("subprocess.check_output", side_effect=OSError):
                self.assertIsNone(source_revision(root))

    def test_public_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "candidate"
            model.mkdir()
            inputs, vocab, bench = (root / name for name in ("inputs", "vocab", "bench"))
            config = model / "config.json"
            for path in (inputs, vocab, bench, config):
                path.write_bytes(path.name.encode())
            args = SimpleNamespace(name="test", data=root, model=model, bench=bench)
            with patch.dict(os.environ, {"PATH": os.environ.get("PATH", os.defpath),
                            "SHELF_API_KEY": "private-value",
                            "LD_LIBRARY_PATH": temp, "SHELF_EXL3_MUL24_FUSED_DECODE": "1",
                            "SHELF_EXL3_MUL24_PREFILL_AB": "private-value"}, clear=True):
                data = result_metadata(args, root / "results/reference", inputs, vocab)
            self.assertEqual(data["environment"], {"SHELF_EXL3_MUL24_FUSED_DECODE": "1"})
            self.assertNotIn(temp, json.dumps(data))
            self.assertNotIn("private-value", json.dumps(data))
            for key, path in [("corpus", inputs), ("vocab", vocab), ("executable", bench),
                              ("model_config", config)]:
                self.assertEqual(data[key + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
