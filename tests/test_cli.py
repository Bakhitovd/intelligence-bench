"""Exercise the public CLI with a local endpoint after intelbench prepare."""

from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from intelbench.core import AIRLINE, GPQA, GSM8K
from intelbench.data import text_cases


class LocalEndpointTest(unittest.TestCase):
    def test_three_suites_and_resume(self):
        self.run_suites(False)

    def test_streaming_three_suites_and_resume(self):
        self.run_suites(True)

    def run_suites(self, stream):
        cache = Path(".intelbench/data")
        if not all((cache / suite).is_dir() for suite in (GSM8K, GPQA, AIRLINE)):
            self.skipTest("Run intelbench prepare first")
        gsm, _ = text_cases(cache, GSM8K)
        gpqa, _ = text_cases(cache, GPQA)
        final_text = {gsm[0][1]: f"The answer is {gsm[0][2]}.", gpqa[0][1]: f"The answer is ({gpqa[0][2]})."}
        keys = {"fixture/agent": "example-agent-token", "fixture/user": "example-user-token"}
        calls = Counter()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body["model"]
                if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != f"Bearer {keys.get(model)}":
                    self.send_error(401)
                    return
                if stream and not calls["gateway"] and body["messages"][-1].get("content") == gsm[0][1]:
                    calls["gateway"] += 1
                    self.send_response(502)
                    self.send_header("CF-Ray", "abcd1234-ATL")
                    self.end_headers()
                    return
                calls["http"] += 1
                if "complete_response" in body:
                    calls["leaked_parameter"] += 1
                last_message = body["messages"][-1]
                prompt = last_message.get("content")
                finish = "stop"
                message = {"role": "assistant"}
                if isinstance(prompt, str) and prompt in final_text:
                    message["content"] = "<think>Q: The answer is 99999.</think> " + final_text[prompt]
                elif model == "fixture/user":
                    calls["simulator"] += 1
                    message["content"] = (
                        "Can you help me look up my airline reservation?" if calls["simulator"] == 1 else "###STOP###"
                    )
                elif body.get("tools") and last_message["role"] != "tool" and not calls["tools"]:
                    calls["tools"] += 1
                    finish = "tool_calls"
                    message["content"] = None
                    message["tool_calls"] = [{
                        "id": "test-get-user", "type": "function", "function": {
                            "name": "get_user_details", "arguments": '{"user_id":"example-user-0"}',
                        },
                    }]
                else:
                    message["content"] = "I can help you look up your reservation."

                raw = json.dumps({
                    "id": f"mock-{calls['http']}", "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125,
                        "completion_tokens_details": {"reasoning_tokens": 9},
                    },
                }).encode()
                if body.get("stream"):
                    calls["stream"] += 1
                    obj = json.loads(raw)
                    obj["object"] = "chat.completion.chunk"
                    usage = obj.pop("usage")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(b": heartbeat\r\n\r\n")

                    def emit(choices, **extra):
                        data = json.dumps({**obj, "choices": choices, **extra})
                        self.wfile.write(f"data: {data}\n\n".encode())

                    def delta(value, reason=None):
                        emit([{"index": 0, "delta": value, "finish_reason": reason}])

                    delta({"role": "assistant", "content": None})
                    if finish == "tool_calls":
                        tool = message["tool_calls"][0]
                        arguments = tool["function"]["arguments"]
                        tool["function"]["arguments"] = arguments[:8]
                        delta({"tool_calls": [{"index": 0, **tool}]})
                        delta({"tool_calls": [{"index": 0, "function": {"arguments": arguments[8:]}}]})
                    else:
                        delta({"reasoning_content": "thinking"})
                        delta({"content": message["content"][:5]})
                        delta({"content": message["content"][5:]})
                    delta({}, finish)
                    if body.get("stream_options", {}).get("include_usage"):
                        calls["usage"] += 1
                        emit([], usage=usage)
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as temporary:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            self.addCleanup(worker.join, 5)
            self.addCleanup(server.shutdown)
            output = Path(temporary) / "smoke"
            environment = {
                **os.environ, "INTELBENCH_API_KEY": keys["fixture/agent"],
                "INTELBENCH_SIM_API_KEY": keys["fixture/user"], "LOGURU_LEVEL": "ERROR",
            }
            command = [
                sys.executable, "-m", "intelbench.cli", "run",
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--model", "fixture/agent",
                "--simulator-model", "fixture/user", "--output", str(output), "--limit", "1", "--timeout", "10",
            ]

            if stream:
                command.append("--stream")

            def invoke(*extra):
                return subprocess.run(command + list(extra), env=environment, timeout=100,
                                      text=True, capture_output=True)

            first = invoke()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            document = json.loads((output / "summary.json").read_text())
            self.assertTrue(document["complete"])
            self.assertEqual(set(document["suites"]), {GSM8K, GPQA, AIRLINE})
            self.assertTrue(all(suite["selection"] == "prefix-smoke" for suite in document["suites"].values()))
            self.assertEqual(document["suites"][GSM8K]["gateway_retries"], int(stream))
            if stream:
                self.assertIn("CF-Ray abcd1234-ATL", first.stderr)
                self.assertEqual(calls["gateway"], 1)
            self.assertEqual(document["suites"][GSM8K]["metrics"]["strict-match"]["correct"], 1)
            self.assertEqual(document["suites"][GPQA]["metrics"]["accuracy"]["correct"], 1)
            self.assertEqual(calls["tools"], 1)
            self.assertGreater(calls["simulator"], 0)
            self.assertEqual(calls["stream"], calls["http"] if stream else 0)
            self.assertEqual(calls["usage"], calls["stream"])
            self.assertEqual(calls["leaked_parameter"], 0)
            airline = document["suites"][AIRLINE]
            self.assertEqual(airline["observed_model_calls_by_role"], airline["model_calls_with_token_usage_by_role"])
            self.assertEqual(document["suites"][GPQA]["responses_with_reasoning"], 1)
            self.assertEqual(json.loads((output / "manifest.json").read_text())["run"]["stream"], stream)
            for artifact in output.rglob("*.json"):
                for secret in keys.values():
                    self.assertNotIn(secret, artifact.read_text())

            count = calls["http"]
            resumed = invoke("--resume")
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            mismatched = invoke("--resume", "--set", "gpqa-diamond.max_tokens=70000")
            self.assertNotEqual(mismatched.returncode, 0)
            self.assertEqual(calls["http"], count)
