import json
import unittest

import httpx

from intelbench.text import read_stream, result_fields


def event(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


def response(body):
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_partial_or_invalid_response(self):
        partial = event({"content": "The answer is A"})
        for ending in ("", "data: [DONE]\n\n", event({}, "stop"), 'data: {"error":"failed"}\n\n'):
            with self.subTest(ending=ending), self.assertRaises(ValueError):
                await read_stream(response(partial + ending))

    async def test_reasoning_only_length_stop_without_usage(self):
        body = event({"reasoning": "The answer is B"}) + event({}, "length") + "data: [DONE]\n\n"
        raw = await read_stream(response(body))
        self.assertEqual(result_fields(raw, 100), ("", "length", None, None))
        self.assertEqual(raw["choices"][0]["message"]["reasoning"], "The answer is B")
