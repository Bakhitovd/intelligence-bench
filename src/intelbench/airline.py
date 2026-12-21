"""Adapter for the pinned official text-mode Airline harness."""

from collections import Counter
import os
import sys

from .core import AIRLINE, COUNTS, digest


def configure(cache):
    checkout = cache / AIRLINE
    sys.path.insert(0, str(checkout / "src"))
    os.environ["TAU2_DATA_DIR"] = str(checkout / "data")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["LITELLM_TELEMETRY"] = "False"
    os.environ.setdefault("LOGURU_LEVEL", "WARNING")


def parameters(settings, endpoint, timeout, token_variable, simulator=False, *, stream=False):
    prefix = "simulator_" if simulator else ""
    args = {key: settings[prefix + key] for key in ("temperature", "top_p", "max_tokens")}
    if stream:
        # LiteLLM joins streamed content and tool-call fragments before tau receives the turn.
        args.update(stream=True, stream_options={"include_usage": True}, complete_response=True)
    extra = {}
    if (reasoning := settings[prefix + "reasoning_effort"]) is not None:
        extra = {"reasoning_effort": reasoning, "chat_template_kwargs": {"clear_thinking": True}}
    return {
        **args, "api_base": endpoint, "timeout": timeout, "extra_body": extra,
        # The official runner archives its config. LiteLLM resolves this reference at request time.
        "api_key": f"os.environ/{token_variable}" if os.environ.get(token_variable) else "local-placeholder",
    }


def score_airline(results, tasks):
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    expected = {task.id: task for task in tasks}
    episodes = {sim.task_id: sim for sim in results.simulations}
    if len(results.simulations) != len(expected) or set(episodes) != set(expected):
        raise ValueError("Airline did not finish every selected case exactly once")
    terminations = Counter()
    stops = Counter()
    token_usage_reported = Counter()
    calls = Counter()
    passed = 0
    for case, episode in episodes.items():
        termination = episode.termination_reason.value
        if termination in {"infrastructure_error", "unexpected_error", "user_error"}:
            raise ValueError(f"Airline infrastructure failure in case {case}: {termination}")
        terminations[termination] += 1
        evaluation = evaluate_simulation(episode, expected[case], EvaluationType.ALL, False, "airline")
        if episode.reward_info is None or episode.reward_info.reward != evaluation.reward:
            raise ValueError(f"Official Airline reward replay differs for case {case}")
        passed += evaluation.reward == 1
        for message in episode.messages:
            if not (raw := getattr(message, "raw_data", None)):
                continue
            calls[message.role] += 1
            token_usage_reported[message.role] += (raw.get("usage") or {}).get("completion_tokens") is not None
            stops[message.role] += raw["choices"][0].get("finish_reason") == "length"
    return {
        "evaluated": len(episodes),
        "metrics": {"pass@1": {"correct": passed, "total": len(episodes), "score": passed / len(episodes)}},
        "termination_reasons": dict(terminations),
        "length_stops_by_role": dict(stops),
        "observed_model_calls_by_role": dict(calls),
        "model_calls_with_token_usage_by_role": dict(token_usage_reported),
    }


def run_airline(source, settings, endpoint, model, simulator, timeout, limit, output, *, stream=False):
    configure(source)
    try:
        from tau2.data_model.simulation import TextRunConfig
        from tau2.domains.airline.environment import get_tasks
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.runner import run_tasks
    except ModuleNotFoundError as exc:
        raise ValueError(f"Airline requires the optional dependencies (missing {exc.name}). Run uv sync --extra airline.") from None

    tasks = get_tasks("base")
    if len(tasks) != COUNTS[AIRLINE] or len({task.id for task in tasks}) != COUNTS[AIRLINE]:
        raise ValueError("Unexpected task count for the Airline base split")
    if any({entry.value for entry in task.evaluation_criteria.reward_basis} != {"DB", "COMMUNICATE"} for task in tasks):
        raise ValueError("Unexpected Airline reward protocol")
    if limit is not None:
        tasks = tasks[:limit]

    output.mkdir(exist_ok=True)
    file = output / "trajectories.json"
    simulator_key = "INTELBENCH_SIM_API_KEY" if simulator["endpoint"] != endpoint or os.environ.get(
        "INTELBENCH_SIM_API_KEY"
    ) else "INTELBENCH_API_KEY"
    config = TextRunConfig(
        domain="airline", agent="llm_agent", user="user_simulator", num_trials=1,
        llm_agent=f"openai/{model}", llm_args_agent=parameters(settings, endpoint, timeout, "INTELBENCH_API_KEY", stream=stream),
        llm_user=f"openai/{simulator['model']}",
        llm_args_user=parameters(settings, simulator["endpoint"], timeout, simulator_key, simulator=True, stream=stream),
        max_steps=settings["max_steps"], seed=settings["seed"], max_concurrency=settings["concurrency"],
        log_level="WARNING", auto_resume=True,
    )
    results = run_tasks(config, tasks, save_path=file, save_dir=output,
                        evaluation_type=EvaluationType.ALL, console_display=False)
    summary = score_airline(results, tasks)
    summary["trajectory_sha256"] = digest(file)
    return summary
