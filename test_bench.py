import unittest

from bench import measure, parse, percentile, summarize
from fixture import serve


class StreamingTests(unittest.TestCase):
    def test_different_clocks_and_multiline_event(self):
        data = [
            b": heartbeat\n",
            b"\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b"\n",
            b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}\n',
            b"\n",
            b'data: {"choices":\n',
            b'data: [{"delta":{"content":"ok"}}]}\n',
            b"\n",
            b'data: {"choices":[],"usage":{"completion_tokens":7}}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        row = parse(data, iter([1, 3, 6, 8, 10]).__next__)
        self.assertEqual(
            [row[k] for k in ("first_event", "first_token", "first_text", "elapsed")], [1, 3, 6, 10]
        )
        self.assertEqual(row["tokens"], 7)

    def test_missing_text_excluded(self):
        with serve() as url:
            a = measure(url, "hidden")
            b = measure(url, "normal")
        self.assertIsNone(a["first_text"])
        self.assertTrue(a["first_token"] < a["elapsed"])
        report = summarize([a, b], 1)
        self.assertEqual(report["first_text"]["n"], 1)
        self.assertEqual(report["first_text"]["p50"], b["first_text"])

    def test_failures_in_denominator(self):
        with serve() as url:
            rows = [measure(url, case) for case in ["error", "broken", "malformed", "normal"]]
        report = summarize(rows, 2)
        self.assertEqual(report["failures"], 3)
        self.assertEqual(report["requests_per_second"], 0.5)
        self.assertEqual(report["elapsed"]["n"], 1)

    def test_no_usage_cannot_be_counted_as_tokens(self):
        row = parse([b'data: {"choices":[]}', b"", b"data: [DONE]", b""], lambda: 1)
        self.assertIsNone(summarize([row], 1)["tokens_per_second"])

    def test_nearest_rank(self):
        self.assertEqual(percentile([4, 1, 9, 2], 0.5), 2)
        self.assertEqual(percentile(list(range(100)), 0.99), 98)
        self.assertIsNone(percentile([], 0.95))

    def test_unterminated_stream(self):
        self.assertRaises(ValueError, parse, [b'data: {"choices":[]}', b""], lambda: 1)
