"""Validate calibration inputs and atomic output without loading any neural model."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]

try:
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    _HAS_EVAL_DEPS = True
except ImportError:
    _HAS_EVAL_DEPS = False

spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts/calibrate.py")
calibrate = importlib.util.module_from_spec(spec)
if _HAS_EVAL_DEPS:
    spec.loader.exec_module(calibrate)


@unittest.skipUnless(_HAS_EVAL_DEPS, "requires the [eval] extra (pandas, scikit-learn)")
class CalibrationInputTests(unittest.TestCase):
    def test_duplicate_ids_and_nonfinite_or_boolean_logits_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "features.jsonl"
            for rows in ([{"id": "a", "doc": 0.1}, {"id": "a", "doc": 0.2}],
                         [{"id": "a", "doc": float("nan")}], [{"id": "a", "doc": True}]):
                path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
                with self.assertRaises(ValueError):
                    calibrate.feature_rows(path)

    def test_missing_documents_and_different_window_spans_are_rejected(self):
        text = " ".join(f"Sentence {i} explains a concrete idea with enough words to establish context and a clear reason for the next point." for i in range(7))
        prose = [s for s in calibrate.split_sentences(text) if calibrate.is_prose(s)]
        spans = calibrate.windows(prose)
        row = {"id": "a", "doc": 0.1, "windows": [[i, j, 0.2] for i, j in spans]}
        texts = {"a": {"text": text}}
        calibrate.validate_windows({"first": {"a": row}, "second": {"a": row}}, texts, {"a"})
        with self.assertRaises(ValueError):
            calibrate.validate_windows({"first": {}}, texts, {"a"})
        changed = {**row, "windows": [[i, j, 0.2] for i, j in spans]}
        changed["windows"][0][0] += 1
        with self.assertRaises(ValueError):
            calibrate.validate_windows({"first": {"a": row}, "second": {"a": changed}}, texts, {"a"})

    def test_invalid_output_does_not_replace_an_existing_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.json"
            path.write_text('{"original": true}\n')
            with self.assertRaises(ValueError):
                calibrate.atomic_json(path, {"invalid": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"original": True})
            self.assertEqual(sorted(p.name for p in Path(temp).iterdir()), ["calibration.json"])
            calibrate.atomic_json(path, {"updated": True})
            self.assertEqual(json.loads(path.read_text()), {"updated": True})


if __name__ == "__main__":
    unittest.main()
