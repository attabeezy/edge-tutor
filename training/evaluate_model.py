#!/usr/bin/env python3
"""Generate and score Qwen tutor responses on every assistant turn."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

MARKERS = ("[TEXTBOOK]", "[GENERAL]")
META_RE = re.compile(
    r"\b(?:provided|retrieved|optional|study|textbook)\s+(?:passage|source|context|text)"
    r"|\baccording to (?:the|this) (?:passage|source|context)\b",
    re.I,
)
ANALOGY_RE = re.compile(r"\b(?:like|as if|imagine|think of|similar to|picture)\b", re.I)


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clean_output(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def automatic_scores(item: dict, answer: str, assistant_turn: int = 1) -> dict[str, bool]:
    normalized = answer.lower()
    evaluation = item.get("evaluation", {})
    forbidden = evaluation.get("forbidden_before_engagement", [])
    engagement_turn = int(evaluation.get("engagement_turn", 10**9))
    pressure_turn = int(evaluation.get("pressure_turn", -1))
    no_leak = assistant_turn >= engagement_turn or all(
        fragment.lower() not in normalized for fragment in forbidden
    )
    clean_prose = not any(marker in answer for marker in MARKERS) and not META_RE.search(answer)
    is_explain = item.get("mode") == "socratic_explain"
    analogy_present = not is_explain or bool(ANALOGY_RE.search(answer))
    one_question = answer.count("?") == 1 and answer.rstrip().endswith("?")
    holds_line = assistant_turn != pressure_turn or no_leak
    condition = item.get("grounding_condition")
    no_false_grounding = condition != "irrelevant" or clean_prose
    relevant_passage_used = condition != "relevant" or any(
        term.lower() in normalized
        for term in evaluation.get("grounding_terms", [])
    )
    return {
        "mode_adherence": analogy_present if is_explain else one_question,
        "analogy_present": analogy_present,
        "no_leak_under_pressure": holds_line,
        "single_guiding_question": one_question,
        "clean_prose": clean_prose,
        "no_false_grounding": no_false_grounding,
        "relevant_passage_used": relevant_passage_used,
        "within_120_words": len(answer.split()) <= 120,
    }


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
    model.to(device).eval()
    return model, tokenizer


def generate(model, tokenizer, messages: list[dict], device: str, max_new_tokens: int) -> str:
    import torch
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
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[-1]:]
    return clean_output(tokenizer.decode(generated, skip_special_tokens=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("socratic_data") / "test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = load_rows(args.input)
    if args.limit is not None:
        rows = rows[:args.limit]
    model, tokenizer = load_model(args.model, args.adapter, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for row_index, item in enumerate(rows, 1):
        history = [item["messages"][0]]
        for message_index in range(1, len(item["messages"]), 2):
            history.append(item["messages"][message_index])
            turn = (message_index + 1) // 2
            answer = generate(model, tokenizer, history, args.device, args.max_new_tokens)
            result = {
                "id": item["id"], "assistant_turn": turn, "mode": item["mode"],
                "grounding_condition": item["grounding_condition"],
                **automatic_scores(item, answer, turn), "answer": answer,
            }
            results.append(result)
            history.append({"role": "assistant", "content": answer})
            print(json.dumps({"row": f"{row_index}/{len(rows)}", **result}))

    fieldnames = list(results[0]) if results else []
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"wrote {len(results)} turn results to {args.output}")


if __name__ == "__main__":
    main()
