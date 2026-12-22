"""Audit saved GSM8K answers locally without printing prompts, reasoning or responses."""

import argparse
from collections import Counter
import json
from pathlib import Path

from intelbench.core import GSM8K, read_json
from intelbench.data import text_cases, validate
from intelbench.text import score_gsm8k


def audit(output, data_dir):
    protocol = read_json(output / "manifest.json")["run"]["protocols"][GSM8K]
    if validate(data_dir, GSM8K) != protocol["inputs"]:
        raise ValueError("Prepared GSM8K inputs differ from this run")
    cases, recipe = text_cases(data_dir, GSM8K)
    counts = Counter()
    finishes = Counter()
    correct = Counter()
    trimmed_correct = Counter()
    for item, _, answer in cases[:protocol["expected"]]:
        path = output / GSM8K / f"{item}.json"
        if not path.exists():
            continue
        record = read_json(path)
        message = record["response"]["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        finishes[record["finish"]] += 1
        counts["saved"] += 1
        counts["empty_content"] += not content
        counts["reasoning_without_content"] += bool(reasoning and not content)
        counts["inline_think_end"] += "</think>" in content
        counts["question_marker_in_content"] += "Q:" in content
        counts["answer_phrase"] += "The answer is " in content
        counts["replacement_character"] += "\ufffd" in content
        scores = score_gsm8k(message.get("content") or "", answer, recipe)
        counts["score_disagreements"] += scores != record["scores"]
        correct.update(scores)
        trimmed_correct.update(score_gsm8k(content.rsplit("</think>", 1)[-1].strip(), answer, recipe))
    if not counts["saved"]:
        raise ValueError("No saved GSM8K cases found")
    return {"counts": dict(counts), "finish": dict(finishes), "rescored_correct": dict(correct),
            "diagnostic_only_after_think_tag": dict(trimmed_correct)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(".intelbench/data"))
    args = parser.parse_args()
    print(json.dumps(audit(args.output, args.data_dir), indent=2))
