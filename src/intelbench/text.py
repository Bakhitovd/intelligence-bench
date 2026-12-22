"""Generate and score GSM8K CoT and GPQA Diamond final answers."""

import asyncio
from collections import Counter
import json
import os
import re
import sys
import time

import httpx

from .core import GSM8K, fingerprint, now, read_json, write_json
from .data import text_cases


def final_answer(content):
    """Some templates supply the opening tag in the prompt, leaving only the closing tag."""
    final = content.rsplit("</think>", 1)[-1]
    if "<think>" in final:
        return ""
    return final.strip()


def score_gsm8k(final, target, recipe):
    """Apply the pinned lm-eval regex filters and numeric normalization."""
    for stop in recipe["generation_kwargs"]["until"]:
        final = final.split(stop, 1)[0]
    metric = recipe["metric_list"][0]

    def normalize(text):
        for expression in metric["regexes_to_ignore"]:
            text = re.sub(expression, "", text)
        return text.lower() if metric["ignore_case"] else text

    scores = {}
    for pipeline in recipe["filter_list"]:
        regex, selector = pipeline["filter"]
        if regex["function"] != "regex" or selector["function"] != "take_first":
            raise ValueError("Unexpected GSM8K filter pipeline")
        matches = re.findall(regex["regex_pattern"], final)
        value = matches[regex.get("group_select", 0)] if matches else "[invalid]"
        if isinstance(value, tuple):
            value = next((group for group in value if group), "[invalid]")
        scores[pipeline["name"]] = normalize(value.strip()) == normalize(target)
    return scores


def score_gpqa(final, answer):
    letters = re.findall(r"(?i)answer is\s*\(?([A-D])\b", final.replace("*", ""))
    return {"accuracy": bool(letters and letters[-1].upper() == answer)}


class CompletionError(ValueError):
    """A protocol failure with a safe message for the CLI."""


class IncompleteStream(CompletionError):
    """The response ended without a complete SSE sequence."""


async def events(response):
    """HTTPX handles UTF-8 and line breaks across network reads."""
    data = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
        elif field == "event" and value.strip() == "error":
            raise CompletionError("Endpoint reported a streaming error")


async def read_stream(response):
    """Reconstruct a single text completion, including the optional trailing usage event."""
    if response.headers.get("content-type", "").split(";")[0].strip().lower() != "text/event-stream":
        raise CompletionError("Expected an SSE chat completion")
    raw = {"object": "chat.completion"}
    parts = {"content": [], "reasoning": [], "reasoning_content": []}
    finish = None
    async for event in events(response):
        if event.strip() == "[DONE]":
            if not finish:
                raise CompletionError("Missing finish reason")
            message = {"role": "assistant", "content": None}
            message.update({key: "".join(values) for key, values in parts.items() if values})
            raw["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
            return raw
        chunk = json.loads(event)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise CompletionError("Invalid completion chunk")
        for key in ("id", "created", "model", "system_fingerprint", "usage"):
            if chunk.get(key) is not None:
                raw[key] = chunk[key]
        choices = chunk["choices"]
        if choices == []:
            continue
        if finish or not isinstance(choices, list) or len(choices) != 1:
            raise CompletionError("Expected one streamed choice")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise CompletionError("Unexpected choice index")
        delta = choice.get("delta")
        if not isinstance(delta, dict) or delta.get("tool_calls"):
            raise CompletionError("Expected a text delta")
        for key, values in parts.items():
            if delta.get(key) is not None:
                if not isinstance(delta[key], str):
                    raise CompletionError("Invalid text fragment")
                values.append(delta[key])
        finish = choice.get("finish_reason")
    raise IncompleteStream("Stream ended before [DONE]")


def result_fields(response, max_tokens):
    choice = response["choices"][0]
    if len(response["choices"]) != 1 or choice.get("finish_reason") not in {"stop", "length", "repetition"}:
        raise ValueError("Expected one completed text choice")
    final = choice["message"].get("content")
    if final is not None and not isinstance(final, str):
        raise ValueError("Expected string content from the endpoint")
    usage = response.get("usage") or {}
    completion = usage.get("completion_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if completion is not None and (type(completion) is not int or not 0 <= completion <= max_tokens):
        raise ValueError("Invalid completion token count")
    if reasoning is not None and (type(reasoning) is not int or completion is None or not 0 <= reasoning <= completion):
        raise ValueError("Invalid reasoning token count")
    return final_answer(final or ""), choice["finish_reason"], completion, reasoning


def run_text(suite, source, settings, endpoint, model, timeout, limit, output, *, stream=False):
    cases, recipe = text_cases(source, suite)
    if limit is not None:
        cases = cases[:limit]
    output.mkdir(exist_ok=True)
    records = asyncio.run(generate(suite, cases, recipe, settings, endpoint, model, timeout, output, stream=stream))
    counts = Counter()
    for record in records:
        for metric, correct in record["scores"].items():
            counts[metric] += correct
    length_stops = [row for row in records if row["finish"] == "length"]
    return {
        "evaluated": len(records),
        "gateway_retries": sum(len(row.get("gateway_failures", [])) for row in records),
        "metrics": {key: {"correct": count, "total": len(records), "score": count / len(records)}
                    for key, count in counts.items()},
        "finish_reasons": dict(Counter(row["finish"] for row in records)),
        "length_stops": len(length_stops),
        "empty_final_answers": sum(row["final_empty"] for row in records),
        "empty_final_at_length_stop": sum(row["final_empty"] for row in length_stops),
        "at_requested_limit": sum(row["completion_tokens"] == settings["max_tokens"] for row in length_stops),
        "reasoning_tokens_reported": sum(row["reasoning_tokens"] is not None for row in records),
        "responses_with_reasoning": sum((row["reasoning_tokens"] or 0) > 0 for row in records),
        "returned_model_ids": sorted({row["response"]["model"] for row in records if row["response"].get("model")}),
    }


RETRY_DELAYS = (2, 5, 15)


async def request_completion(client, url, payload, case):
    """Retry each interrupted request from scratch, discarding all partial deltas."""
    failures = []
    while True:
        response = None
        try:
            if payload.get("stream"):
                async with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    return await read_stream(response), failures
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json(), failures
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status not in {502, 503, 504, 524}:
                raise
            failure = {"utc": now(), "status": status}
            detail = f"HTTP {status}"
        except (httpx.RemoteProtocolError, httpx.ReadError, IncompleteStream) as exc:
            detail = type(exc).__name__
            failure = {"utc": now(), "error": detail}
        detail += f" at {failure['utc']}"
        if response is not None:
            ray = response.headers.get("cf-ray", "")
            if re.fullmatch(r"[0-9A-Fa-f]+(?:-[A-Za-z]+)?", ray):
                failure["cf_ray"] = ray
                detail += f" CF-Ray {ray}"
        failures.append(failure)
        if len(failures) > len(RETRY_DELAYS):
            raise CompletionError(f"{detail}, exhausted {len(RETRY_DELAYS)} retries. Repeat with --resume.")
        delay = RETRY_DELAYS[len(failures) - 1]
        print(f"{case} {detail}, retry {len(failures)}/{len(RETRY_DELAYS)} in {delay}s", file=sys.stderr, flush=True)
        await asyncio.sleep(delay)


async def generate(suite, cases, recipe, settings, endpoint, model, timeout, output, *, stream=False):
    token = os.environ.get("INTELBENCH_API_KEY")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    sampling = {key: value for key, value in settings.items() if key != "concurrency" and value is not None}

    if stream:
        sampling.update(stream=True, stream_options={"include_usage": True})

    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(timeout, connect=min(timeout, 10))) as client:
        async def evaluate(case):
            item, prompt, answer = case
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}], **sampling}
            signature = fingerprint(payload)
            filename = output / f"{item}.json"
            if filename.is_file():
                record = read_json(filename)
                if record["signature"] != signature or record["id"] != item:
                    raise ValueError(f"Cached response signature mismatch for {suite}/{item}")
                return record
            start = time.monotonic()
            try:
                raw, failures = await request_completion(client, endpoint + "/chat/completions", payload, f"{suite}/{item}")
                final, finish, completion, reasoning = result_fields(raw, settings["max_tokens"])
            except CompletionError as exc:
                raise ValueError(f"{suite}/{item} failed: {exc}") from None
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                status = f" (HTTP {exc.response.status_code})" if isinstance(exc, httpx.HTTPStatusError) else ""
                raise ValueError(f"{suite}/{item} failed: {exc.__class__.__name__}{status}") from None
            record = {
                "id": item, "signature": signature, "finish": finish,
                "completion_tokens": completion, "reasoning_tokens": reasoning,
                "final_empty": not final.strip(), "response": raw, "seconds": time.monotonic() - start,
                "scores": score_gsm8k(final, answer, recipe) if suite == GSM8K else score_gpqa(final, answer),
            }
            if failures:
                record["gateway_failures"] = failures
            write_json(filename, record)
            return record

        records = []
        remaining = iter(cases)

        async def worker():
            for case in remaining:
                records.append(await evaluate(case))
                if len(records) % 50 == 0:
                    print(f"{suite} recorded {len(records)}/{len(cases)}", flush=True)

        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(len(cases), settings["concurrency"])):
                    group.create_task(worker())
        except* (ValueError, OSError) as error:
            raise error.exceptions[0] from None
    return records
