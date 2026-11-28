"""Stream routing tests; fixture outputs are not measured detector scores."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("score_stream", Path(__file__).resolve().parents[1] / "score_stream.py")
streamer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(streamer)


class TextOnlyFixture:
    instances = []

    def __init__(self, keep_loaded=False):
        assert keep_loaded is True
        self.calls = []
        self.instances.append(self)

    def detect(self, text):
        self.calls.append(text)
        return type("FixtureResult", (), {"to_dict": lambda self: {"observed_text": text, "fixture_only": True}})()


class StreamTests(unittest.TestCase):
    def setUp(self):
        TextOnlyFixture.instances = []

    def test_loads_once_and_only_passes_current_text(self):
        requests = [{"id": "one", "text": "First text."}, {"id": "other", "text": "Different text."},
                    {"id": "three", "text": "First text."}]
        output = io.StringIO()
        streamer.serve([json.dumps(r) for r in requests], output, TextOnlyFixture)
        results = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(TextOnlyFixture.instances), 1)
        self.assertEqual(TextOnlyFixture.instances[0].calls, [r['text'] for r in requests])
        self.assertEqual(results[0]['result'], results[2]['result'])

    def test_history_and_time_metadata_do_not_trigger_scoring(self):
        output = io.StringIO()
        streamer.serve([json.dumps({"text": "A text.", "history": ["Other text."]}),
                        json.dumps({"text": "A text.", "time": 42})], output, TextOnlyFixture)
        self.assertEqual(TextOnlyFixture.instances, [])
        self.assertTrue(all('error' in json.loads(line) for line in output.getvalue().splitlines()))

    def test_file_preserves_exact_crlf_and_edge_whitespace(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "essay.txt"
            text = "\r\nThe original claim.\r\nIts qualification.\r\n"
            path.write_bytes(text.encode())
            self.assertEqual(streamer.request_text({"file": str(path)}), text)

    def test_invalid_line_does_not_poison_next_request(self):
        output = io.StringIO()
        streamer.serve(['{bad-json', json.dumps({"text": "A valid next request."})], output, TextOnlyFixture)
        results = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertIn('error', results[0])
        self.assertEqual(results[1]['result']['observed_text'], 'A valid next request.')

    def test_model_failure_resets_instance_without_exposing_its_message(self):
        class FailsOnce(TextOnlyFixture):
            failed = False

            def detect(self, text):
                if not self.failed:
                    type(self).failed = True
                    raise ValueError('PRIVATE INPUT MUST NOT APPEAR')
                return super().detect(text)
        output = io.StringIO()
        streamer.serve([json.dumps({'text': 'First.'}), json.dumps({'text': 'Second.'})], output, FailsOnce)
        results = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(results[0]['error'], 'ValueError')
        self.assertNotIn('PRIVATE INPUT', output.getvalue())
        self.assertEqual(results[1]['result']['observed_text'], 'Second.')
        self.assertEqual(len(TextOnlyFixture.instances), 2)


if __name__ == "__main__":
    unittest.main()
