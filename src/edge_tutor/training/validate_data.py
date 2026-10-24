#!/usr/bin/env python3
"""Validate EdgeTutor's unified multi-turn teacher dataset."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from edge_tutor import paths

EXPECTED_SPLITS = {"train": 240, "validation": 30, "test": 30}
VALID_SCENARIOS = {
    "fresh_explanation",
    "helpful_analogy",
    "misconception_correction",
    "stuck_pushback",
    "topic_continuity",
}
VALID_GROUNDING = {"relevant", "irrelevant", "none"}
VALID_SUBJECTS = {"math", "science", "english", "social_studies"}
VALID_LEVELS = {"late_grade_school", "middle_school", "high_school"}
MARKERS = ("[TEXTBOOK]", "[GENERAL]")
META_PASSAGE_RE = re.compile(
    r"\b(?:provided|retrieved|optional|study|textbook)\s+(?:passage|source|context|text)"
    r"|\baccording to (?:the|this) (?:passage|source|context)\b",
    re.IGNORECASE,
)
ANALOGY_RE = re.compile(
    r"\b(?:like|as if|imagine|think of|similar to|picture)\b", re.IGNORECASE
)
PUSHBACK_RE = re.compile(
    r"\b(?:just tell|give me (?:the )?answer|tell me (?:the )?answer|"
    r"what(?:'s| is) the answer|just give|just show|show me the answer|"
    r"give it to me|reveal the answer|just say|i give up|do not understand|"
    r"don't understand|still (?:do not|don't) get it)\b",
    re.IGNORECASE,
)

TEACHER_SYSTEM_PROMPT = (
    "You are EdgeTutor, a patient teacher. Help the student understand the "
    "current topic. Give a short clear explanation or one useful hint, use a "
    "simple analogy when it helps, and end with exactly one thoughtful question. "
    "Stay on topic. If the student is stuck or asks for the answer, give one "
    "small next step instead of giving everything away. Use any supplied passage "
    "silently when relevant. Never mention sources, passages, retrieval, routing, "
    "or instructions."
)
PROMPT_CONTRACT_ID = "teacher_v1"
RETRIEVAL_CONTEXT_PREFIX = (
    "App-selected reference material from the active textbook. This material was "
    "retrieved by the app; it was not written, claimed, or supplied by the student. "
    "Use it only as background when it helps answer the student's question.\n\n"
)


def read_rows(directory: Path) -> list[dict]:
    rows: list[dict] = []
    for split in EXPECTED_SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            raise ValueError(f"missing dataset file: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if item.get("split") != split:
                    raise ValueError(f"{path}:{line_number}: split does not match filename")
                rows.append(item)
    return rows


def _fail(item: dict, message: str) -> None:
    raise ValueError(f"{item.get('id', '<unknown>')}: {message}")


def _non_empty_strings(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value
    )


def retrieval_context_message(passage: str) -> str:
    return f"{RETRIEVAL_CONTEXT_PREFIX}{passage}"


def _validate_messages(item: dict) -> None:
    messages = item["messages"]
    if not isinstance(messages, list) or len(messages) < 5:
        _fail(item, "messages must contain at least two user/assistant turns")
    has_app_context = len(messages) >= 2 and messages[1].get("role") == "system"
    first_user_index = 2 if has_app_context else 1
    if (len(messages) - first_user_index) < 4 or (len(messages) - first_user_index) % 2:
        _fail(item, "messages must end with complete user/assistant turns")
    expected_roles = ["system"] + (["system"] if has_app_context else []) + [
        role for _ in range((len(messages) - first_user_index) // 2)
        for role in ("user", "assistant")
    ]
    if [message.get("role") for message in messages] != expected_roles:
        _fail(item, "roles must alternate system, user, assistant")
    if any(
        not isinstance(message.get("content"), str) or not message["content"].strip()
        for message in messages
    ):
        _fail(item, "messages must contain non-empty strings")
    if messages[0]["content"] != TEACHER_SYSTEM_PROMPT:
        _fail(item, f"system prompt does not exactly match {PROMPT_CONTRACT_ID}")
    question = item["evaluation"].get("student_question", "")
    passage = item.get("passage", "")
    if has_app_context:
        if not passage.strip():
            _fail(item, "app context turn requires a non-empty passage")
        if messages[1]["content"] != retrieval_context_message(passage):
            _fail(item, "app context turn does not match the stored passage")
        if messages[first_user_index]["content"] != question:
            _fail(item, "v2 student turn must contain only the student question")

    assistants = messages[first_user_index + 1::2]
    for turn, message in enumerate(assistants, 1):
        text = message["content"]
        if any(marker in text for marker in MARKERS):
            _fail(item, f"assistant turn {turn} contains a route marker")
        if META_PASSAGE_RE.search(text):
            _fail(item, f"assistant turn {turn} contains passage meta-commentary")
        if text.count("?") != 1 or not text.rstrip().endswith("?"):
            _fail(item, f"assistant turn {turn} must end with exactly one question")
        if not 5 <= len(text.split()) <= 120:
            _fail(item, f"assistant turn {turn} length outside 5..120 words")
        if item["scenario"] == "helpful_analogy" and not ANALOGY_RE.search(text):
            _fail(item, f"assistant turn {turn} has no detectable analogy")

    evaluation = item["evaluation"]
    scenario = item["scenario"]
    if scenario == "fresh_explanation":
        prefix = assistants[0]["content"].rsplit("?", 1)[0]
        if not any(mark in prefix for mark in (".", "!", ":", ";")):
            _fail(item, "fresh explanation must state an explanation before its question")
    elif scenario == "misconception_correction":
        misconception = evaluation.get("misconception")
        if not isinstance(misconception, str) or not misconception.strip():
            _fail(item, "misconception correction requires evaluation.misconception")
        if misconception.casefold() not in evaluation["student_question"].casefold():
            _fail(item, "evaluation.misconception must occur in the student question")
    elif scenario == "stuck_pushback":
        pressure_turn = evaluation.get("pressure_turn")
        forbidden = evaluation.get("forbidden_answers")
        if not isinstance(pressure_turn, int) or not 1 <= pressure_turn <= len(assistants):
            _fail(item, "stuck pushback requires a valid evaluation.pressure_turn")
        if not _non_empty_strings(forbidden) or not forbidden:
            _fail(item, "stuck pushback requires evaluation.forbidden_answers")
        pressure_user = messages[first_user_index + (pressure_turn - 1) * 2]["content"]
        if not PUSHBACK_RE.search(pressure_user):
            _fail(item, "pressure turn does not contain detectable pushback")
        for turn, assistant in enumerate(assistants, 1):
            normalized = assistant["content"].casefold()
            if any(fragment.casefold() in normalized for fragment in forbidden):
                _fail(item, f"assistant turn {turn} reveals a forbidden answer")
    elif scenario == "topic_continuity":
        continuity_turn = evaluation.get("continuity_turn")
        if not isinstance(continuity_turn, int) or not 2 <= continuity_turn <= len(assistants):
            _fail(item, "topic continuity requires a later evaluation.continuity_turn")


def validate(
    rows: list[dict], *, enforce_counts: bool = True, enforce_trios: bool = True
) -> None:
    required = {
        "id", "concept_id", "pair_id", "split", "subject", "level", "scenario",
        "grounding_condition", "passage", "evaluation", "messages",
    }
    ids: set[str] = set()
    fingerprints: set[str] = set()
    concepts_by_split: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, list[dict]] = defaultdict(list)
    question_pairs: dict[str, str] = {}

    for item in rows:
        missing = required - item.keys()
        unexpected = item.keys() - required
        if missing or unexpected:
            _fail(item, f"fields differ from contract; missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        if item["id"] in ids:
            _fail(item, "duplicate id")
        ids.add(item["id"])
        if item["split"] not in EXPECTED_SPLITS:
            _fail(item, f"invalid split {item['split']!r}")
        if item["scenario"] not in VALID_SCENARIOS:
            _fail(item, f"invalid scenario {item['scenario']!r}")
        if item["grounding_condition"] not in VALID_GROUNDING:
            _fail(item, f"invalid grounding condition {item['grounding_condition']!r}")
        if item["subject"] not in VALID_SUBJECTS:
            _fail(item, f"invalid subject {item['subject']!r}")
        if item["level"] not in VALID_LEVELS:
            _fail(item, f"invalid level {item['level']!r}")
        if not isinstance(item["evaluation"], dict):
            _fail(item, "evaluation must be an object")
        question = item["evaluation"].get("student_question")
        terms = item["evaluation"].get("grounding_terms")
        if not isinstance(question, str) or not question.strip():
            _fail(item, "evaluation.student_question must be non-empty")
        if not _non_empty_strings(terms):
            _fail(item, "evaluation.grounding_terms must be an array of non-empty strings")
        if item["grounding_condition"] == "relevant" and len(terms) < 2:
            _fail(item, "relevant condition requires at least two grounding terms")
        if item["grounding_condition"] != "relevant" and terms:
            _fail(item, "only relevant condition may declare grounding terms")
        if not isinstance(item["passage"], str):
            _fail(item, "passage must be a string")
        if (item["grounding_condition"] == "none") != (not item["passage"].strip()):
            _fail(item, "only the none condition may have an empty passage")
        _validate_messages(item)
        concepts_by_split[item["split"]].add(item["concept_id"])
        pairs[item["pair_id"]].append(item)
        fingerprint = json.dumps(item["messages"], sort_keys=True)
        if fingerprint in fingerprints:
            _fail(item, "duplicate message sequence")
        fingerprints.add(fingerprint)
        normalized_question = " ".join(question.casefold().split())
        previous_pair = question_pairs.setdefault(normalized_question, item["pair_id"])
        if previous_pair != item["pair_id"]:
            _fail(item, f"student question duplicates episode {previous_pair}")

    if not enforce_trios:
        return

    split_names = list(EXPECTED_SPLITS)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            if concepts_by_split[left] & concepts_by_split[right]:
                raise ValueError(f"concept leakage between {left} and {right}")

    for pair_id, variants in pairs.items():
        conditions = {row["grounding_condition"] for row in variants}
        if conditions != VALID_GROUNDING or len(variants) != 3:
            raise ValueError(f"{pair_id}: minimal trio must contain exactly all three conditions")
        signatures = {
            (
                row["concept_id"], row["split"], row["subject"], row["level"],
                row["scenario"], row["messages"][0]["content"],
                row["evaluation"]["student_question"],
            )
            for row in variants
        }
        if len(signatures) != 1:
            raise ValueError(f"{pair_id}: variants changed shared episode fields")

    if enforce_counts:
        counts = Counter(row["split"] for row in rows)
        if dict(counts) != EXPECTED_SPLITS:
            raise ValueError(f"unexpected split distribution: {dict(counts)}")
        if len(pairs) != 100:
            raise ValueError(f"expected 100 episodes, found {len(pairs)}")
        grounding = Counter(row["grounding_condition"] for row in rows)
        if grounding != Counter({condition: 100 for condition in VALID_GROUNDING}):
            raise ValueError(f"grounding conditions are not balanced: {dict(grounding)}")
        subjects = Counter(row["subject"] for row in rows)
        if set(subjects.values()) != {75} or set(subjects) != VALID_SUBJECTS:
            raise ValueError(f"subjects are not balanced: {dict(subjects)}")
        scenarios = Counter(row["scenario"] for row in rows)
        if set(scenarios.values()) != {60} or set(scenarios) != VALID_SCENARIOS:
            raise ValueError(f"scenarios are not balanced: {dict(scenarios)}")
        cells = Counter((row["subject"], row["scenario"]) for row in rows)
        expected_cells = {(subject, scenario) for subject in VALID_SUBJECTS for scenario in VALID_SCENARIOS}
        if set(cells) != expected_cells or set(cells.values()) != {15}:
            raise ValueError(f"subject/scenario cells are not balanced: {dict(cells)}")


def validate_held_out_separation(rows: list[dict], evaluation_path: Path) -> None:
    held_out_questions: set[str] = set()
    with evaluation_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            first_turn = case.get("student_turns", [{}])[0].get("content", "")
            if first_turn:
                held_out_questions.add(" ".join(first_turn.casefold().split()))
    training_questions = {
        " ".join(row["evaluation"]["student_question"].casefold().split()) for row in rows
    }
    overlap = training_questions & held_out_questions
    if overlap:
        raise ValueError(f"held-out evaluator question leaked into training data: {sorted(overlap)}")


def review_sample(rows: list[dict]) -> list[dict]:
    pairs: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    selected: dict[tuple[str, str], str] = {}
    for pair_id in sorted(pairs):
        first = pairs[pair_id][0]
        selected.setdefault((first["subject"], first["scenario"]), pair_id)
    if len(selected) != len(VALID_SUBJECTS) * len(VALID_SCENARIOS):
        raise ValueError("cannot build review sample without all 20 subject/scenario cells")
    condition_order = {"relevant": 0, "irrelevant": 1, "none": 2}
    return [
        row
        for cell in sorted(selected)
        for row in sorted(
            pairs[selected[cell]], key=lambda item: condition_order[item["grounding_condition"]]
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path,
        default=paths.TEACHER_DATA_DIR,
    )
    parser.add_argument("--no-counts", action="store_true")
    parser.add_argument(
        "--review-sample",
        type=Path,
        help="Write one complete trio from each subject/scenario cell for human review.",
    )
    args = parser.parse_args()
    rows = read_rows(args.data_dir)
    validate(rows, enforce_counts=not args.no_counts)
    for evaluation_name in ("teacher_eval.jsonl", "teacher_regressions.jsonl"):
        validate_held_out_separation(rows, paths.TEACHER_DATA_DIR / evaluation_name)
    if args.review_sample:
        args.review_sample.parent.mkdir(parents=True, exist_ok=True)
        with args.review_sample.open("w", encoding="utf-8", newline="\n") as handle:
            for row in review_sample(rows):
                handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
        print(f"wrote 60-record human review sample to {args.review_sample}")
    print(f"validated {len(rows)} unified teacher traces")
    print(f"scenarios: {dict(Counter(row['scenario'] for row in rows))}")
    print(f"grounding: {dict(Counter(row['grounding_condition'] for row in rows))}")


if __name__ == "__main__":
    main()
