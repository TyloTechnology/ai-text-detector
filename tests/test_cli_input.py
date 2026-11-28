"""Verify exact CLI input handling without loading or mocking any detector probability."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("owenizer_cli", ROOT / "owenizer_detect.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class EchoInput:
    def detect(self, text):
        self.text = text
        return self

    def to_dict(self):
        return {"observed_text": self.text}


class CLIInputTests(unittest.TestCase):
    def test_file_and_stdin_preserve_crlf(self):
        text = "The argument.\r\n\r\nIts qualification.\r\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(cli, "OwenizerDetector", EchoInput):
            path = Path(temp) / "essay.txt"
            path.write_bytes(text.encode("utf-8"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli.main(["--json", str(path)])
            self.assertEqual(json.loads(out.getvalue())["observed_text"], text)
            out = io.StringIO()
            stdin = io.TextIOWrapper(io.BytesIO(text.encode("utf-8")), encoding="utf-8")
            with patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(out):
                cli.main(["--json"])
            self.assertEqual(json.loads(out.getvalue())["observed_text"], text)


if __name__ == "__main__":
    unittest.main()
