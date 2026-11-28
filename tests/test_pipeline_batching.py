"""Batching and classifier lifetime regressions; no torch, weights or inference."""
import ast
import hashlib
import inspect
import sys
import textwrap
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

# Works both under detector/tests and while reviewing this proposed test file.
for parent in Path(__file__).resolve().parents:
    candidates = (parent, parent / 'owenizer-detector')
    detector_root = next((p for p in candidates if (p / 'owenizer_detector/pipeline.py').is_file()), None)
    if detector_root is not None:
        break
else:
    raise RuntimeError('Cannot locate detector package')
sys.path.insert(0, str(detector_root))
from owenizer_detector import pipeline


class FakeClassifier:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def logits(self, texts):
        if not texts:
            raise AssertionError('Empty classifier batch')
        self.calls.append(list(texts))
        return [int.from_bytes(hashlib.sha256((self.name + text).encode()).digest()[:2], 'big') / 10000 - 3 for text in texts]


def detector_with_transformed_detect(transform):
    """Derive a batching-only oracle/mutation, preserving current calibration logic."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(pipeline.OwenizerDetector.detect)))
    tree = transform.visit(tree)
    ast.fix_missing_locations(tree)
    namespace = dict(vars(pipeline))
    exec(compile(tree, '<batching-test-variant>', 'exec'), namespace)
    return type('DetectorVariant', (pipeline.OwenizerDetector,), {'detect': namespace['detect']})


class CombinedBatchOracle(ast.NodeTransformer):
    def visit_Assign(self, node):
        self.generic_visit(node)
        if ast.unparse(node) == 'logits = model.logits([text])':
            node.value.args[0] = ast.BinOp(left=ast.List(elts=[ast.Name(id='text', ctx=ast.Load())], ctx=ast.Load()), op=ast.Add(), right=ast.Name(id='win_texts', ctx=ast.Load()))
        return node

    def visit_If(self, node):
        if ast.unparse(node.test) == 'win_texts' and len(node.body) == 1 and ast.unparse(node.body[0]) == 'logits.extend(model.logits(win_texts))':
            return None
        return self.generic_visit(node)


class OmitLocalRelease(ast.NodeTransformer):
    def visit_Delete(self, node):
        if len(node.targets) == 1 and ast.unparse(node.targets[0]) == 'model':
            return None
        return node


class PipelineBatchingTests(unittest.TestCase):
    def setUp(self):
        self.fake_models = types.ModuleType('owenizer_detector.models')
        self.fake_models.Classifier = FakeClassifier
        self.fake_models.Binoculars = FakeClassifier
        self.fake_models.span_features = lambda *args: None
        self.model_patch = patch.dict(sys.modules, {'owenizer_detector.models': self.fake_models})
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def check_scoring(self, text):
        candidate = pipeline.OwenizerDetector(keep_loaded=True)
        oracle = detector_with_transformed_detect(CombinedBatchOracle())(keep_loaded=True)
        self.assertEqual(candidate.detect(text).to_dict(), oracle.detect(text).to_dict())
        for name in candidate.cal['classifiers']:
            calls = candidate._models[name].calls
            original_calls = oracle._models[name].calls
            self.assertEqual(len(original_calls), 1)
            self.assertEqual(calls[0], [text])
            self.assertEqual([value for batch in calls for value in batch], original_calls[0])
            self.assertEqual(len(calls), 2 if len(original_calls[0]) > 1 else 1)

    def test_empty(self):
        self.check_scoring('')

    def test_fragments(self):
        self.check_scoring('# Title\n\nHi!\n\n- One small list entry.')

    def test_one_sentence(self):
        self.check_scoring('This sentence has enough words to be scored.')

    def test_many_windows(self):
        self.check_scoring(' '.join('Sentence number %d has enough words to form a prose window.' % i for i in range(16)))

    def test_unicode_abbreviations_and_paragraphs(self):
        self.check_scoring('Dr. Stone used 3.5 units in the first experiment. “These are useful results,” she said.\n\nA later experiment used different inputs and yielded comparable results.')

    def check_lifetime(self, keep_loaded, detector_type=pipeline.OwenizerDetector):
        references, events = {}, []
        outer = self
        class LifetimeClassifier(FakeClassifier):
            def __init__(self, name):
                prior_alive = {key: ref() is not None for key, ref in references.items()}
                if not all(alive == keep_loaded for alive in prior_alive.values()):
                    raise AssertionError('Prior classifier lifetime differs from keep_loaded')
                super().__init__(name)
                references[name] = weakref.ref(self)
                events.append(prior_alive)
        self.fake_models.Classifier = LifetimeClassifier
        detector = detector_type(keep_loaded=keep_loaded)
        detector.detect('This sentence has enough words to be scored.')
        outer.assertEqual(len(events), len(detector.cal['classifiers']))
        outer.assertTrue(all((ref() is not None) == keep_loaded for ref in references.values()))
        outer.assertEqual(set(detector._models), set(references) if keep_loaded else set())
        del detector
        outer.assertTrue(all(ref() is None for ref in references.values()))

    def test_releases_classifier_before_loading_next(self):
        self.check_lifetime(False)

    def test_keep_loaded_retains_classifiers(self):
        self.check_lifetime(True)

    def test_lifetime_check_detects_missing_local_release(self):
        broken = detector_with_transformed_detect(OmitLocalRelease())
        with self.assertRaisesRegex(AssertionError, 'Prior classifier lifetime differs'):
            self.check_lifetime(False, broken)


if __name__ == '__main__':
    unittest.main()
