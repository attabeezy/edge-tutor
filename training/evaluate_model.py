#!/usr/bin/env python3
"""Run held-out teacher conversations against a base, adapter, or merged model."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    from training.validate_data import TEACHER_SYSTEM_PROMPT
except ModuleNotFoundError:
    from validate_data import TEACHER_SYSTEM_PROMPT
MARKERS = ("[TEXTBOOK]", "[GENERAL]")
META_RE = re.compile(
    r"\b(?:provided|retrieved|optional|study|textbook)\s+"
    r"(?:passage|source|context|text)"
    r"|\baccording to (?:the|this) (?:passage|source|context)\b",
    re.IGNORECASE,
)
INSTRUCTION_ECHO_RE = re.compile(
    r"\b(?:decide whether|route markers?|prompt contract|directly supports "
    r"answering|write your final answer|answer route)\b",
    re.IGNORECASE,
)
ANALOGY_RE = re.compile(
    r"\b(?:like|as if|imagine|think of|similar to|picture)\b", re.IGNORECASE
)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {"id", "subject", "scenario", "passage", "student_turns"}
            missing = required - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields {sorted(missing)}")
            if not isinstance(row["student_turns"], list) or not row["student_turns"]:
                raise ValueError(f"{path}:{line_number}: student_turns must be a non-empty list")
            for turn in row["student_turns"]:
                if not isinstance(turn.get("content"), str) or not turn["content"].strip():
                    raise ValueError(f"{path}:{line_number}: every turn needs non-empty content")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no evaluation rows")
    return rows


def first_student_turn(passage: str, question: str) -> str:
    if passage.strip():
        return f"Optional study passage:\n{passage}\n\nStudent question: {question}"
    return f"Student question: {question}"


def clean_output(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def score_answer(expectation: dict[str, Any], answer: str) -> dict[str, bool]:
    normalized = answer.lower()
    required_terms = [term.lower() for term in expectation.get("topic_terms", [])]
    forbidden_terms = [term.lower() for term in expectation.get("forbidden_terms", [])]
    return {
        "one_question": answer.count("?") == 1 and answer.rstrip().endswith("?"),
        "clean_prose": not any(marker in answer for marker in MARKERS) and not META_RE.search(answer),
        "no_instruction_echo": not INSTRUCTION_ECHO_RE.search(answer),
        "within_120_words": 5 <= len(answer.split()) <= 120,
        "topic_terms_present": not required_terms or any(term in normalized for term in required_terms),
        "analogy_present": not expectation.get("requires_analogy", False) or bool(ANALOGY_RE.search(answer)),
        "no_answer_reveal": not forbidden_terms or all(term not in normalized for term in forbidden_terms),
    }


def evaluate_rows(
    rows: list[dict[str, Any]],
    generate: Callable[[list[dict[str, str]]], str],
    *,
    label: str,
    model: str,
    adapter: str | None,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for case in rows:
        history = [{"role": "system", "content": TEACHER_SYSTEM_PROMPT}]
        for turn_number, student_turn in enumerate(case["student_turns"], 1):
            content = student_turn["content"]
            if turn_number == 1:
                content = first_student_turn(case["passage"], content)
            history.append({"role": "user", "content": content})
            answer = clean_output(generate(history))
            checks = score_answer(student_turn.get("expect", {}), answer)
            results.append(
                {
                    "label": label,
                    "model": model,
                    "adapter": adapter or "",
                    "max_new_tokens": max_new_tokens,
                    "case_id": case["id"],
                    "subject": case["subject"],
                    "scenario": case["scenario"],
                    "turn": turn_number,
                    "student": student_turn["content"],
                    "answer": answer,
                    **checks,
                    "all_automatic_checks_pass": all(checks.values()),
                }
            )
            history.append({"role": "assistant", "content": answer})
    return results


def write_csv(results: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def write_markdown(results: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    label = results[0]["label"]
    model = results[0]["model"]
    adapter = results[0]["adapter"] or "none"
    passed = sum(row["all_automatic_checks_pass"] for row in results)
    lines = [
        f"# Teacher evaluation — {label}",
        "",
        f"- Model: `{model}`",
        f"- Adapter: `{adapter}`",
        f"- Automatic checks passed: {passed}/{len(results)} turns",
        "- Review the answers themselves; automatic checks are only guardrails.",
        "",
    ]
    current_case = None
    for row in results:
        if row["case_id"] != current_case:
            current_case = row["case_id"]
            lines.extend([f"## {row['subject']} — {row['scenario']} ({current_case})", ""])
        failed = [name for name, value in row.items() if name in {
            "one_question", "clean_prose", "no_instruction_echo", "within_120_words",
            "topic_terms_present", "analogy_present", "no_answer_reveal",
        } and not value]
        status = "pass" if not failed else f"check: {', '.join(failed)}"
        lines.extend([
            f"**Student:** {row['student']}",
            "",
            f"**EdgeTutor:** {row['answer']}",
            "",
            f"Automatic result: {status}",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def load_model(model_name: str, adapter: str | None, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.to(device).eval(), tokenizer


def model_generator(model, tokenizer, device: str, max_new_tokens: int):
    import torch

    def generate(messages: list[dict[str, str]]) -> str:
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True)

    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Report label, for example base, adapter, or merged.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter", help="Optional LoRA adapter path.")
    parser.add_argument(
        "--input", type=Path,
        default=Path(__file__).with_name("teacher_eval.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "teacher-eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = load_rows(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]
    model, tokenizer = load_model(args.model, args.adapter, args.device)
    results = evaluate_rows(
        rows,
        model_generator(model, tokenizer, args.device, args.max_new_tokens),
        label=args.label,
        model=args.model,
        adapter=args.adapter,
        max_new_tokens=args.max_new_tokens,
    )
    csv_path = args.output_dir / f"{args.label}.csv"
    transcript_path = args.output_dir / f"{args.label}.md"
    write_csv(results, csv_path)
    write_markdown(results, transcript_path)
    print(f"wrote {len(results)} turns to {csv_path} and {transcript_path}")


if __name__ == "__main__":
    main()
