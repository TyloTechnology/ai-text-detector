"""Fingerprint actual loaded checkpoint state even when a Hub commit hint is absent."""
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
path = ROOT.parent / "tylo-humanizer/skill-revisions/owenize/scripts/evaluate.py"
_HAS_PRIVATE_HELPER = path.is_file()
if _HAS_PRIVATE_HELPER:
    spec = importlib.util.spec_from_file_location("owenize_evaluation", path)
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
else:
    evaluation = None


@unittest.skipUnless(_HAS_PRIVATE_HELPER, "requires the private owenize evaluation helper (tylo-humanizer/skill-revisions)")
class WeightIdentityTests(unittest.TestCase):
    def test_missing_commit_hint_is_supported_and_weight_changes_are_detected(self):
        model = torch.nn.Linear(3, 1)
        model.config = SimpleNamespace(to_dict=lambda: {"model_type": "test"})
        first = evaluation.model_identity(model)
        self.assertEqual(first['devices'], ['cpu'])
        self.assertIsNone(first["commit_hint"])
        self.assertEqual(first, evaluation.model_identity(model))
        with torch.no_grad():
            model.weight.add_(0.5)
        self.assertNotEqual(first["checkpoint_sha256"], evaluation.model_identity(model)["checkpoint_sha256"])

    def test_persistent_buffers_and_dtype_are_part_of_checkpoint_identity(self):
        model = torch.nn.Linear(2, 1)
        model.register_buffer("retained_state", torch.tensor([1.0]))
        first = evaluation.model_identity(model)["checkpoint_sha256"]
        model.retained_state.add_(1)
        second = evaluation.model_identity(model)["checkpoint_sha256"]
        self.assertNotEqual(first, second)
        self.assertNotEqual(second, evaluation.model_identity(model.double())["checkpoint_sha256"])


if __name__ == "__main__":
    unittest.main()
