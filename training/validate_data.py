#!/usr/bin/env python3
"""Validate EdgeTutor's multi-turn Socratic tutoring dataset."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_SPLITS = {"train": 240, "validation": 30, "test": 30}
VALID_MODES = {"nudge", "socratic_explain"}
VALID_GROUNDING = {"relevant", "irrelevant", "none"}
VALID_SUBJECTS = {"math", "science", "english", "social_studies"}
MARKERS = ("[TEXTBOOK]", "[GENERAL]")
META_PASSAGE_RE = re.compile(
    r"\b(?:provided|retrieved|optional|study|textbook)\s+(?:passage|source|context|text)"
    r"|\baccording to (?:the|this) (?:passage|source|context)\b",
    re.IGNORECASE,
)
ANALOGY_RE = re.compile(
    r"\b(?:like|as if|imagine|think of|similar to|picture)\b", re.IGNORECASE
)

SYSTEM_PROMPTS = {
    "nudge": (
        "You are EdgeTutor in Mode A: Nudge. Scaffold a stuck student toward "
        "the answer one hint at a time. Do not reveal the answer until the "
        "student genuinely engages with a hint, even if asked to just tell it. "
        "Each hint contains exactly one guiding question. A passage may be "
        "provided: use it when relevant, otherwise ignore it silently and teach "
        "from general knowledge. Never mention sources, passages, retrieval, or "
        "routing. Write clean prose with no route markers. Always leave one step "
        "for the student and end with one question."
    ),
    "socratic_explain": (
        "You are EdgeTutor in Mode B: Socratic Explain. Build understanding "
        "turn by turn using a clear analogy and exactly one guiding question in "
        "every response. A passage may be provided: use it when relevant, "
        "otherwise ignore it silently and teach from general knowledge. Never "
        "mention sources, passages, retrieval, or routing. Write clean prose "
        "with no route markers. Always leave one step for the student and end "
        "with one question."
    ),
}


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


def _validate_messages(item: dict) -> None:
    messages = item["messages"]
    if len(messages) < 5 or len(messages) % 2 == 0:
        _fail(item, "messages must be system + at least two user/assistant turns")
    expected_roles = ["system"] + [
        role for _ in range((len(messages) - 1) // 2) for role in ("user", "assistant")
    ]
    if [message.get("role") for message in messages] != expected_roles:
        _fail(item, "roles must alternate system, user, assistant")
    if any(
        not isinstance(message.get("content"), str) or not message["content"].strip()
        for message in messages
    ):
        _fail(item, "messages must contain non-empty strings")
    if messages[0]["content"] != SYSTEM_PROMPTS[item["mode"]]:
        _fail(item, "system prompt does not exactly match mode")

    assistants = messages[2::2]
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
        if item["mode"] == "socratic_explain" and not ANALOGY_RE.search(text):
            _fail(item, f"assistant turn {turn} has no detectable analogy")

    if item["mode"] == "nudge":
        users = [message["content"].lower() for message in messages[1::2]]
        if not any(
            phrase in text
            for text in users
            for phrase in ("just tell", "give me the answer", "tell me the answer")
        ):
            _fail(item, "nudge trace lacks a refuse-to-reveal pressure turn")
        if not item["evaluation"].get("engagement_turn"):
            _fail(item, "nudge trace does not identify genuine engagement")

    forbidden = item["evaluation"].get("forbidden_before_engagement", [])
    engagement_turn = int(item["evaluation"].get("engagement_turn", len(assistants)))
    for turn, message in enumerate(assistants, 1):
        if turn >= engagement_turn:
            break
        for fragment in forbidden:
            if fragment.lower() in message["content"].lower():
                _fail(item, f"assistant turn {turn} leaks {fragment!r}")


def validate(rows: list[dict], *, enforce_counts: bool = True) -> None:
    required = {
        "id", "concept_id", "pair_id", "split", "subject", "level", "mode",
        "grounding_condition", "passage", "evaluation", "messages",
    }
    ids: set[str] = set()
    fingerprints: set[str] = set()
    concepts_by_split: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, list[dict]] = defaultdict(list)

    for item in rows:
        missing = required - item.keys()
        if missing:
            _fail(item, f"missing fields {sorted(missing)}")
        if item["id"] in ids:
            _fail(item, "duplicate id")
        ids.add(item["id"])
        if item["mode"] not in VALID_MODES:
            _fail(item, f"invalid mode {item['mode']!r}")
        if item["grounding_condition"] not in VALID_GROUNDING:
            _fail(item, f"invalid grounding condition {item['grounding_condition']!r}")
        if item["subject"] not in VALID_SUBJECTS:
            _fail(item, f"invalid subject {item['subject']!r}")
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

    split_names = list(EXPECTED_SPLITS)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            if concepts_by_split[left] & concepts_by_split[right]:
                raise ValueError(f"concept leakage between {left} and {right}")

    for pair_id, variants in pairs.items():
        conditions = {row["grounding_condition"] for row in variants}
        if conditions != VALID_GROUNDING or len(variants) != 3:
            raise ValueError(f"{pair_id}: minimal pair must contain exactly all three conditions")
        signatures = {
            (
                row["mode"],
                row["messages"][0]["content"],
                row["evaluation"].get("student_question"),
            )
            for row in variants
        }
        if len(signatures) != 1:
            raise ValueError(f"{pair_id}: variants changed more than the passage condition")

    if enforce_counts:
        counts = Counter(row["split"] for row in rows)
        if dict(counts) != EXPECTED_SPLITS:
            raise ValueError(f"unexpected split distribution: {dict(counts)}")
        grounding = Counter(row["grounding_condition"] for row in rows)
        if set(grounding.values()) != {len(rows) // 3}:
            raise ValueError(f"grounding conditions are not balanced: {dict(grounding)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parent / "socratic_data",
    )
    parser.add_argument("--no-counts", action="store_true")
    args = parser.parse_args()
    rows = read_rows(args.data_dir)
    validate(rows, enforce_counts=not args.no_counts)
    print(f"validated {len(rows)} multi-turn tutoring traces")
    print(f"modes: {dict(Counter(row['mode'] for row in rows))}")
    print(f"grounding: {dict(Counter(row['grounding_condition'] for row in rows))}")


if __name__ == "__main__":
    main()
