# IntelBench

Evaluate a deployed model through its OpenAI-compatible Chat Completions API. The harness follows an AgentX-style workflow with a separate CLI, resolved settings, and a run directory. It measures task quality and writes one score per benchmark. [AgentX standalone workflow](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/docs/agentx-standalone.md)

IntelBench uses Python 3.12 or 3.13 on Linux. Install with uv and have Git available for the Airline source checkout. [uv documentation](https://docs.astral.sh/uv/)

```bash
uv sync --locked --extra airline
uv run --locked --extra airline intelbench prepare
```

`prepare` fetches the pinned upstream inputs into `.intelbench/data` and verifies them. Use the same `--data-dir` with both commands to share a cache. To install and run only the text suites, omit `--extra airline` and select the suites with `--suite gsm8k-cot gpqa-diamond` during preparation and evaluation.

## Run against a deployment

```bash
uv run --locked --extra airline intelbench run \
  --base-url http://127.0.0.1:8000/v1 \
  --model zai-org/GLM-5.3-Flash \
  --model-revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c \
  --suite gsm8k-cot gpqa-diamond tau3-airline \
  --set gpqa-diamond.temperature=1 \
  --set gpqa-diamond.top_p=0.95 \
  --set gpqa-diamond.reasoning_effort=max \
  --set gpqa-diamond.max_tokens=65536 \
  --output artifacts/galaxy-glm53-v1
```

The flags above spell out the default GPQA settings. Add `--plan` to print the complete settings and input revisions before making requests. For a transport smoke test, add `--limit 1` and use a separate output directory. Smoke results are labeled `prefix-smoke`. A full run can take many hours, especially with maximum thinking. Run profiles sequentially, with request or episode concurrency set independently for each suite through `--set SUITE.concurrency=N`.

For an authenticated endpoint, set the environment variable `INTELBENCH_API_KEY`. Airline uses the candidate as the user simulator by default, matching the Galaxy baseline. Pass `--simulator-model`, `--simulator-base-url`, and `--simulator-revision` to hold another simulator fixed across candidate models. Use `INTELBENCH_SIM_API_KEY` for its credentials if needed.

The default protocol sends GLM-style `reasoning_effort` and, for Airline, `chat_template_kwargs.clear_thinking`. For an endpoint that needs other effort values, override the relevant per-suite settings. Use JSON `null` to omit an effort field and its associated Airline chat-template options. Airline requires tool-calling support. A provider may report reasoning token usage, which the harness records when returned.

## Streaming through a proxy

Add `--stream` to the run command to request OpenAI-compatible Server-Sent Events for GSM8K, GPQA and both Airline roles. The default uses ordinary JSON responses. Streaming requests include `stream_options.include_usage`. The text suites assemble final content separately from reasoning and require a finish reason and `[DONE]` before saving a case. Airline uses LiteLLM to assemble each turn, including tool calls.

Streaming can help with HTTP 524 when the endpoint sends chunks promptly and the proxy forwards them. A long wait for the first chunk or buffering can still trigger a timeout. Check the route with `--stream --limit 1` in a separate smoke directory.

Use a fresh output directory when switching transport or updating the runner. Resume an interrupted streaming run by repeating the same command with both `--stream` and `--resume`.

GSM8K and GPQA retry HTTP 502, 503, 504 and 524 responses, remote protocol errors, read errors and streams that close before `[DONE]` after 2, 5 and 15 seconds. Each retry discards the partial response. Retries repeat the same request and leave other workers running. Diagnostics include UTC time and the Cloudflare Ray ID when available. Successful cases record prior gateway failures and elapsed time including backoff. The suite summary counts retries for saved cases. If retries run out, repeat the command with `--resume` on the same runner version. A gateway failure can leave the original generation running on the server.

To inspect an unexpectedly low GSM8K score, run `uv run --locked --extra airline python scripts/check_gsm8k.py artifacts/galaxy-glm53-v1` with the original output directory. This reads saved responses and reports aggregate counts, including original and rescored accuracy. For inline reasoning, a separate diagnostic counts every case missing `</think>` as incorrect, keeping the full saved denominator. It makes no model requests and leaves official scores intact.

## Initial protocol

| Suite | Cases | Defaults | Metrics |
|---|---:|---|---|
| GSM8K CoT | 1,319 | Eight fixed CoT demonstrations, greedy generation, maximum reasoning, seed 42, 16,384 output tokens | Strict match and flexible extraction |
| GPQA Diamond | 198 | Zero shot, fixed choice permutation, maximum reasoning, temperature 1, top-p 0.95, seed 42, 65,536 output tokens | Final-choice accuracy |
| τ³ Airline | 50 | Official text harness, full `base` split, one trial, seed 300, 200 steps, greedy agent and simulator, maximum agent reasoning at 8,192 tokens and low simulator reasoning at 2,048 tokens | Official state and communication reward, pass@1 |

GSM8K and GPQA extract the final answer after the last inline `</think>` before applying stop strings or scoring. An unmatched `<think>` produces an empty answer. Plain content passes through when neither tag is present. The raw response is preserved. Output-budget stops remain in the denominator, and the summary counts length stops and empty final answers. Each text suite archives the observed reasoning counts when reported. The Airline adapter independently replays the official rewards over the saved trajectories. [GSM8K snapshot](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) · [GSM8K CoT recipe](https://github.com/EleutherAI/lm-evaluation-harness/blob/b315ef3b05176acc9732bb7fdec116abe1ecc476/lm_eval/tasks/gsm8k/gsm8k-cot.yaml) · [GPQA author release](https://github.com/idavidrein/gpqa) · [Official τ³ harness](https://github.com/sierra-research/tau2-bench)

## Artifacts and comparison

- `manifest.json` records model and simulator identities, endpoint paths, the configured hyperparameters, exact input revisions and hashes, and the runner hash.
- Each text suite saves one response per case, including the request fingerprint, final score and API usage. Airline saves the official trajectory checkpoint and its digest.
- Each suite writes its own `summary.json`. The root summary is emitted after all selected suites complete. Repeat the same command with `--resume` to reuse completed cases. A changed model revision, selection, setting, or runner hash requires a new run directory.
- A future leaderboard can ingest completed root summaries and their manifests. Compare one metric at a time within the same per-suite protocol ID and runner version. For Airline, also verify that the simulator deployment matches. Publish the aggregate summaries and provenance, and keep raw responses and trajectories in the run archive.

The December 9–10 Galaxy run is the baseline for this protocol. Its original harness ran the suites concurrently with changing GPQA client counts. IntelBench runs suites sequentially and exposes the concurrency for each suite. Score parity was checked against the existing saved answers and trajectories. Those historical measurements are 96.97% GSM8K strict match, 97.12% GSM8K flexible extraction, 89.90% GPQA, and 84.00% Airline.

Run the local API and resume regression after preparation with `uv run --locked --extra airline python -m unittest discover -s tests -v`.
