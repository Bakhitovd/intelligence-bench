"""Audit saved GSM8K answers locally without printing prompts, reasoning or responses."""

import argparse
from collections import Counter
import json
from pathlib import Path

from intelbench.core import GSM8K, read_json
from intelbench.data import text_cases, validate
from intelbench.text import final_answer, score_gsm8k


def audit(output, data_dir):
    protocol = read_json(output / "manifest.json")["run"]["protocols"][GSM8K]
    if validate(data_dir, GSM8K) != protocol["inputs"]:
        raise ValueError("Prepared GSM8K inputs differ from this run")
    cases, recipe = text_cases(data_dir, GSM8K)
    counts = Counter()
    finishes = Counter()
    correct = Counter()
    saved_correct = Counter()
    tagged_correct = Counter()
    changed = 0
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
        final = final_answer(content)
        tagged = "</think>" in content
        counts["q_before_think_end"] += tagged and "Q:" in content.rsplit("</think>", 1)[0]
        counts["length_without_think_end"] += record["finish"] == "length" and not tagged
        counts["empty_after_extraction"] += not final
        counts["replacement_in_tagged_final"] += tagged and "\ufffd" in final
        scores = score_gsm8k(final, answer, recipe)
        changed += scores != record["scores"]
        saved_correct.update(record["scores"])
        correct.update(scores)
        if tagged:
            tagged_correct.update(scores)
    if not counts["saved"]:
        raise ValueError("No saved GSM8K cases found")

    def metrics(totals):
        return {name: {"correct": totals[name], "total": counts["saved"], "score": totals[name] / counts["saved"]}
                for name in correct}

    report = {"counts": dict(counts), "expected": protocol["expected"], "finish": dict(finishes),
              "changed_cases": changed, "original": metrics(saved_correct), "rescored": metrics(correct)}
    if counts["inline_think_end"]:
        # Some templates omit the opening tag. A truncated reasoning trace may look like plain text.
        report["diagnostic_missing_end_scored_wrong"] = metrics(tagged_correct)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(".intelbench/data"))
    args = parser.parse_args()
    print(json.dumps(audit(args.output, args.data_dir), indent=2))
