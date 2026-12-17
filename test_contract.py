import unittest
from bench import parse


class BadStream(unittest.TestCase):
    def test_reject_ambiguous_delta(self):
        for part in (b'{"choices":[null]}', b'{"choices":[{"delta":false}]}',
                     b'{"choices":[],"usage":{"completion_tokens":-1}}',
                     b'{"choices":[{},{}]}', b'{"choices":[{"delta":{"content":0}}]}'):
            with self.assertRaises(ValueError):
                parse([b'data: '+part, b'', b'data: [DONE]', b''], lambda:1)
