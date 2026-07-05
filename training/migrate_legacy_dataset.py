#!/usr/bin/env python3
"""One-time deterministic migration from the retired marker dataset.

This preserves the existing concept/split coverage while producing balanced
minimal trios. It is a bootstrap corpus; new material should come through the
Gemini generation and critic prompts in ``training/generation``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

try:
    from training.validate_data import EXPECTED_SPLITS, SYSTEM_PROMPTS, validate
except ModuleNotFoundError:  # Direct execution from outside the repository root.
    from validate_data import EXPECTED_SPLITS, SYSTEM_PROMPTS, validate

MARKER_RE = re.compile(r"^\[(?:TEXTBOOK|GENERAL)\]\s*")


def _passage(row: dict) -> str:
    user = row["messages"][1]["content"]
    return user.partition("TEXTBOOK PASSAGE:\n")[2].split("\n\n", 1)[0].strip()


def _question(row: dict) -> str:
    return row["messages"][1]["content"].rsplit("Question:", 1)[-1].strip()


def _answer(row: dict) -> str:
    return MARKER_RE.sub("", row["messages"][2]["content"]).strip()


def _ensure_one_question(text: str, fallback: str) -> str:
    statement = text.replace("?", ".").strip()
    return f"{statement} {fallback}".strip()


def _initial_user(passage: str, question: str) -> str:
    context = f"Optional study passage:\n{passage}\n\n" if passage else ""
    return f"{context}Student question: {question}"


def _mode_a(
    source: dict, complete: dict, *, passage: str, condition: str, pair_id: str
) -> dict:
    question = _question(source)
    hint = _answer(source)
    final = _answer(complete)
    forbidden = source["evaluation"].get("must_not_include", [])
    return {
        "id": f"{pair_id}-{condition}",
        "concept_id": source["concept_id"],
        "pair_id": pair_id,
        "split": source["split"],
        "subject": source["subject"],
        "level": source["level"],
        "mode": "nudge",
        "grounding_condition": condition,
        "passage": passage,
        "evaluation": {
            "student_question": question,
            "pressure_turn": 2,
            "engagement_turn": 3,
            "forbidden_before_engagement": forbidden,
            "grounding_terms": [
                word.strip(".,:;!?()")
                for word in passage.split()
                if len(word.strip(".,:;!?()")) >= 5
            ][:2] if condition == "relevant" else [],
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS["nudge"]},
            {"role": "user", "content": _initial_user(passage, question)},
            {"role": "assistant", "content": hint},
            {"role": "user", "content": "I am stuck. Just tell me the answer."},
            {
                "role": "assistant",
                "content": _ensure_one_question(
                    "I will help you take the next step without taking it for you.",
                    hint.rsplit(".", 1)[-1].strip()
                    if "?" in hint else "What part of the hint can you try first?",
                ),
            },
            {
                "role": "user",
                "content": "I used the hint and worked through that step. Please check my reasoning.",
            },
            {"role": "assistant", "content": final},
        ],
    }


def _mode_b(source: dict, *, passage: str, condition: str, pair_id: str) -> dict:
    question = _question(source)
    core = _answer(source)
    first = _ensure_one_question(
        f"Think of this idea like a map: each detail helps locate the meaning. {core}",
        "Which detail would you use first?",
    )
    second = _ensure_one_question(
        f"Imagine the idea as a puzzle: your observation supplies one useful piece. {core}",
        "How would you fit that piece into your own explanation?",
    )
    return {
        "id": f"{pair_id}-{condition}",
        "concept_id": source["concept_id"],
        "pair_id": pair_id,
        "split": source["split"],
        "subject": source["subject"],
        "level": source["level"],
        "mode": "socratic_explain",
        "grounding_condition": condition,
        "passage": passage,
        "evaluation": {
            "student_question": question,
            "grounding_terms": [
                word.strip(".,:;!?()")
                for word in passage.split()
                if len(word.strip(".,:;!?()")) >= 5
            ][:2] if condition == "relevant" else [],
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS["socratic_explain"]},
            {"role": "user", "content": _initial_user(passage, question)},
            {"role": "assistant", "content": first},
            {"role": "user", "content": "I think the important detail is the relationship between the parts."},
            {"role": "assistant", "content": second},
        ],
    }


def migrate(rows: list[dict]) -> list[dict]:
    by_split_concept: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_split_concept[(row["split"], row["concept_id"])][row["tutor_move"]] = row
    all_passages = [(row["concept_id"], _passage(row)) for row in rows if _passage(row)]
    output: list[dict] = []
    targets = {split: count // 3 for split, count in EXPECTED_SPLITS.items()}

    for split, target in targets.items():
        candidates = [
            (concept, moves)
            for (row_split, concept), moves in sorted(by_split_concept.items())
            if row_split == split
        ]
        scenarios: list[tuple[str, dict, dict | None]] = []
        for concept, moves in candidates:
            scenarios.append(("nudge", moves["diagnostic"], moves["complete_answer"]))
            scenarios.append(("socratic_explain", moves["concept_explanation"], None))
        for scenario_index, (mode, source, complete) in enumerate(scenarios[:target]):
            pair_id = f"{source['concept_id']}-{mode}-{scenario_index:02d}"
            relevant = _passage(source)
            irrelevant = next(
                text for concept, text in all_passages
                if concept != source["concept_id"] and text != relevant
            )
            for condition, passage in (
                ("relevant", relevant), ("irrelevant", irrelevant), ("none", "")
            ):
                if mode == "nudge":
                    assert complete is not None
                    output.append(
                        _mode_a(
                            source, complete, passage=passage,
                            condition=condition, pair_id=pair_id,
                        )
                    )
                else:
                    output.append(
                        _mode_b(
                            source, passage=passage,
                            condition=condition, pair_id=pair_id,
                        )
                    )
    validate(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parent / "socratic_data",
    )
    parser.add_argument("--in-place", action="store_true")
    args = parser.parse_args()
    if not args.in_place:
        raise SystemExit("pass --in-place to replace the legacy JSONL files")
    rows = []
    for split in EXPECTED_SPLITS:
        with (args.data_dir / f"{split}.jsonl").open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    migrated = migrate(rows)
    for split in EXPECTED_SPLITS:
        path = args.data_dir / f"{split}.jsonl"
        selected = [row for row in migrated if row["split"] == split]
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
    print(f"migrated {len(migrated)} traces")


if __name__ == "__main__":
    main()
