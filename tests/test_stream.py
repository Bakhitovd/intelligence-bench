import json
import unittest
from unittest.mock import patch

import httpx

from intelbench.text import request_completion, read_stream, result_fields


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

    async def test_inline_reasoning_is_never_scored_as_final(self):
        for content, expected in [
            ("Q: answer is A</think> The answer is B", "The answer is B"),
            ("<think>The answer is C", ""),
            ("The answer is D", "The answer is D"),
        ]:
            body = event({"content": content}, "length") + "data: [DONE]\n\n"
            raw = await read_stream(response(body))
            self.assertEqual(result_fields(raw, 100)[0], expected)
            self.assertEqual(raw["choices"][0]["message"]["content"], content)

    async def test_gateway_retries_are_bounded(self):
        for status, attempts in [(502, 4), (503, 4), (504, 4), (524, 4), (401, 1)]:
            requests = []

            def respond(request):
                requests.append(request.content)
                return httpx.Response(status)

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                with patch("intelbench.text.asyncio.sleep") as sleep:
                    error = httpx.HTTPStatusError if status == 401 else ValueError
                    with self.assertRaises(error):
                        await request_completion(client, "http://localhost/chat/completions", {"seed": 42}, "case")
                    self.assertEqual(sleep.await_count, attempts - 1)
                    self.assertEqual(requests, [b'{"seed":42}'] * attempts)

    async def test_interrupted_stream_discards_partial_text(self):
        class Interrupted(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield event({"content": "partial"}).encode()
                raise httpx.RemoteProtocolError("incomplete chunked read")

        headers = {"content-type": "text/event-stream", "cf-ray": "abcd-YYZ"}
        replies = iter([
            httpx.Response(200, headers=headers, stream=Interrupted()),
            response(event({"content": "truncated"})),
            response(event({"content": "complete"}, "stop") + "data: [DONE]\n\n"),
        ])
        transport = httpx.MockTransport(lambda request: next(replies))
        async with httpx.AsyncClient(transport=transport) as client:
            with patch("intelbench.text.asyncio.sleep"):
                raw, failures = await request_completion(client, "http://localhost/chat", {"stream": True}, "case")
        self.assertEqual(raw["choices"][0]["message"]["content"], "complete")
        self.assertEqual([f["error"] for f in failures], ["RemoteProtocolError", "IncompleteStream"])
        self.assertEqual(failures[0]["cf_ray"], "abcd-YYZ")
