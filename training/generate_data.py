#!/usr/bin/env python3
"""Generate, critic-filter, validate, and atomically install teacher JSONL data."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

try:
    from training.validate_data import (
        EXPECTED_SPLITS,
        TEACHER_SYSTEM_PROMPT,
        VALID_SCENARIOS,
        validate,
    )
except ModuleNotFoundError:  # Direct execution from outside the repository root.
    from validate_data import EXPECTED_SPLITS, TEACHER_SYSTEM_PROMPT, VALID_SCENARIOS, validate

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
DEEPSEEK_API_ROOT = "https://api.deepseek.com"
OPENROUTER_API_ROOT = "https://openrouter.ai/api/v1"
# deepseek-chat rejects max_tokens above its output ceiling. OpenRouter is
# routed to the same backend model here, so the same ceiling applies.
DEEPSEEK_MAX_OUTPUT_TOKENS = 8192
PROVIDERS = {
    "deepseek": {
        "model": "deepseek-chat",
        "key_variable": "DEEPSEEK_API_KEY",
        "request_interval": 0.5,
    },
    "gemini": {
        "model": "gemini-3.5-flash",
        "key_variable": "GEMINI_API_KEY",
        "request_interval": 3.2,
    },
    "openrouter": {
        "model": "deepseek/deepseek-chat",
        "key_variable": "OPENROUTER_API_KEY",
        "request_interval": 0.5,
    },
}
DEFAULT_PROVIDER = "deepseek"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
CONDITIONS = ("relevant", "irrelevant", "none")
SUBJECTS = ("math", "science", "english", "social_studies")
SCENARIOS = (
    "fresh_explanation",
    "helpful_analogy",
    "misconception_correction",
    "stuck_pushback",
    "topic_continuity",
)
LEVELS = ("late_grade_school", "middle_school", "high_school")
VERBOSE = False


def load_topic_plan() -> dict[str, dict[str, list[str]]]:
    path = Path(__file__).with_name("generation") / "topic_plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    expected_cells = {
        (subject, scenario) for subject in SUBJECTS for scenario in SCENARIOS
    }
    actual_cells = {
        (subject, scenario)
        for subject, scenarios in plan.items()
        for scenario in scenarios
    }
    if actual_cells != expected_cells:
        raise ValueError("topic plan must contain every subject/scenario cell exactly once")
    topics = [
        topic
        for subject in SUBJECTS
        for scenario in SCENARIOS
        for topic in plan[subject][scenario]
    ]
    if any(len(plan[subject][scenario]) != 5 for subject, scenario in expected_cells):
        raise ValueError("topic plan must contain five topics in every cell")
    if len({" ".join(topic.casefold().split()) for topic in topics}) != 100:
        raise ValueError("topic plan must contain 100 unique topics")
    return plan


TOPIC_PLAN = load_topic_plan()


def topic_level(topic: str) -> str:
    normalized = topic.casefold()
    high_school_markers = (
        "slope", "derivative", "correlation", "pythagorean", "quadratic",
        "exponent rules", "genetic instructions", "evolution", "natural selection",
        "thesis statement", "counterargument", "active and passive voice",
        "claim across paragraphs", "inflation", "trade balance",
    )
    late_grade_markers = (
        "place value", "equivalent fractions", "division with remainders",
        "probability of a simple event", "particle model", "water cycle",
        "verbs showing", "similes and metaphors", "main idea", "paragraph structure",
        "sentence fragment", "subject and predicate", "map scale",
        "primary versus secondary",
    )
    if any(marker in normalized for marker in high_school_markers):
        return "high_school"
    if any(marker in normalized for marker in late_grade_markers):
        return "late_grade_school"
    return "middle_school"


class GenerationError(RuntimeError):
    """A retryable generation or response error."""


class QuotaExhausted(GenerationError):
    """Gemini quota remained unavailable after its requested retry delay."""


class PacedClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout: float = 180,
        retries: int = 5,
        request_interval: float = 3.2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.request_interval = request_interval
        self._last_request_at = 0.0

    def _pace_request(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        wait = self.request_interval - elapsed
        if wait > 0:
            event("rate_limit_wait", wait_seconds=round(wait, 1))
            time.sleep(wait)
        self._last_request_at = time.monotonic()


class GeminiClient(PacedClient):
    @staticmethod
    def _server_retry_delay(exc: urllib.error.HTTPError, detail: str) -> float | None:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        try:
            payload = json.loads(detail)
            details = payload.get("error", {}).get("details", [])
            for item in details:
                if item.get("@type", "").endswith("RetryInfo"):
                    value = str(item.get("retryDelay", ""))
                    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)s", value)
                    if match:
                        return float(match.group(1))
        except (json.JSONDecodeError, AttributeError):
            pass
        match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", detail, re.IGNORECASE)
        return float(match.group(1)) if match else None

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        response_schema: dict[str, Any] | None = None,
    ) -> Any:
        endpoint = f"{API_ROOT}/models/{self.model}:generateContent"
        generation_config: dict[str, Any] = {
            "responseMimeType": "application/json",
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_schema is not None:
            generation_config["responseSchema"] = response_schema
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": generation_config,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
        )
        consecutive_quota_errors = 0
        for attempt in range(self.retries + 1):
            try:
                self._pace_request()
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.load(response)
                consecutive_quota_errors = 0
                candidates = payload.get("candidates", [])
                if not candidates:
                    feedback = payload.get("promptFeedback", {})
                    raise GenerationError(f"Gemini returned no candidate: {feedback}")
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(part.get("text", "") for part in parts).strip()
                if not text:
                    raise GenerationError("Gemini returned an empty candidate")
                return json.loads(text)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                retryable = exc.code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt >= self.retries:
                    raise GenerationError(f"Gemini HTTP {exc.code}: {detail}") from exc
                if exc.code == 429:
                    consecutive_quota_errors += 1
                    if consecutive_quota_errors >= 2:
                        raise QuotaExhausted(
                            "Gemini quota is still unavailable after the server-directed "
                            "wait. Check the project's active RPM, TPM, and RPD limits in "
                            "AI Studio, wait for the applicable reset, or enable billing. "
                            "Accepted pairs remain checkpointed."
                        ) from exc
                server_delay = self._server_retry_delay(exc, detail)
                delay = (
                    server_delay + 1.0
                    if server_delay is not None
                    else min(30.0, (2**attempt) + random.random())
                )
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=f"HTTP {exc.code}")
                time.sleep(delay)
            except QuotaExhausted:
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, GenerationError) as exc:
                if attempt >= self.retries:
                    raise GenerationError(str(exc)) from exc
                delay = min(30.0, (2**attempt) + random.random())
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=str(exc)[:160])
                time.sleep(delay)
        raise AssertionError("unreachable")


class DeepSeekClient(PacedClient):
    @staticmethod
    def _retry_delay(exc: urllib.error.HTTPError) -> float | None:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return None

    @staticmethod
    def _strip_fences(text: str) -> str:
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        return match.group(1) if match else text

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        response_schema: dict[str, Any] | None = None,
    ) -> Any:
        del response_schema  # DeepSeek has no server-side schema; callers validate locally.
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": min(max_output_tokens, DEEPSEEK_MAX_OUTPUT_TOKENS),
                "response_format": {"type": "json_object"},
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{DEEPSEEK_API_ROOT}/chat/completions",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        for attempt in range(self.retries + 1):
            try:
                self._pace_request()
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.load(response)
                choices = payload.get("choices", [])
                if not choices:
                    raise GenerationError(f"DeepSeek returned no choice: {payload}")
                if choices[0].get("finish_reason") == "length":
                    raise GenerationError("DeepSeek output hit max_tokens; JSON is truncated")
                text = str(choices[0].get("message", {}).get("content", "")).strip()
                if not text:
                    raise GenerationError("DeepSeek returned an empty message")
                return json.loads(self._strip_fences(text))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                retryable = exc.code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt >= self.retries:
                    raise GenerationError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
                server_delay = self._retry_delay(exc)
                delay = (
                    server_delay + 1.0
                    if server_delay is not None
                    else min(30.0, (2**attempt) + random.random())
                )
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=f"HTTP {exc.code}")
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, GenerationError) as exc:
                if attempt >= self.retries:
                    raise GenerationError(str(exc)) from exc
                delay = min(30.0, (2**attempt) + random.random())
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=str(exc)[:160])
                time.sleep(delay)
        raise AssertionError("unreachable")


class OpenRouterClient(PacedClient):
    """JSON generation through OpenRouter's OpenAI-compatible chat completions API."""

    @staticmethod
    def _retry_delay(exc: urllib.error.HTTPError) -> float | None:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return None

    @staticmethod
    def _strip_fences(text: str) -> str:
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        return match.group(1) if match else text

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        response_schema: dict[str, Any] | None = None,
    ) -> Any:
        response_format = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "edgetutor_generation",
                    "strict": True,
                    "schema": response_schema,
                },
            }
            if response_schema is not None
            else {"type": "json_object"}
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": min(max_output_tokens, DEEPSEEK_MAX_OUTPUT_TOKENS),
                "response_format": response_format,
                "provider": {"require_parameters": True},
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{OPENROUTER_API_ROOT}/chat/completions",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/edge-tutor",
                "X-Title": "EdgeTutor dataset generation",
            },
        )
        for attempt in range(self.retries + 1):
            try:
                self._pace_request()
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.load(response)
                choices = payload.get("choices", [])
                if not choices:
                    raise GenerationError(f"OpenRouter returned no choice: {payload}")
                if choices[0].get("finish_reason") == "length":
                    raise GenerationError("OpenRouter output hit max_tokens; JSON is truncated")
                text = str(choices[0].get("message", {}).get("content", "")).strip()
                if not text:
                    raise GenerationError("OpenRouter returned an empty message")
                return json.loads(self._strip_fences(text))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                retryable = exc.code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt >= self.retries:
                    raise GenerationError(f"OpenRouter HTTP {exc.code}: {detail}") from exc
                server_delay = self._retry_delay(exc)
                delay = (
                    server_delay + 1.0
                    if server_delay is not None
                    else min(30.0, (2**attempt) + random.random())
                )
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=f"HTTP {exc.code}")
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, GenerationError) as exc:
                if attempt >= self.retries:
                    raise GenerationError(str(exc)) from exc
                delay = min(30.0, (2**attempt) + random.random())
                event("retry", attempt=attempt + 1, wait_seconds=round(delay, 1), reason=str(exc)[:160])
                time.sleep(delay)
        raise AssertionError("unreachable")


def event(kind: str, **fields: Any) -> None:
    """Emit detailed JSON only when verbose logging is requested."""
    if VERBOSE:
        tqdm.write(json.dumps({"event": kind, **fields}, ensure_ascii=True))


def notice(message: str) -> None:
    """Write a concise message without corrupting an active progress bar."""
    tqdm.write(message)


def repair_feedback(exc: Exception) -> str | None:
    """Return model-actionable feedback, excluding transport/provider failures."""
    reason = str(exc)
    transport_markers = (
        "HTTP ",
        "urlopen error",
        "timed out",
        "timeout",
        "connection",
        "socket",
        "quota",
        "rate limit",
    )
    return None if any(marker.casefold() in reason.casefold() for marker in transport_markers) else reason


def read_env_value(path: Path, name: str) -> str:
    """Read one value from a simple dotenv file without mutating os.environ."""
    if not path.is_file():
        return ""
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if separator and key.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            return value.strip()
    return ""


def resolve_api_key(env_file: Path, key_variable: str) -> tuple[str, str]:
    """Resolve credentials without accepting secrets in command arguments."""
    process_key = os.environ.get(key_variable, "").strip()
    if process_key:
        return process_key, "environment"
    file_key = read_env_value(env_file, key_variable)
    if file_key:
        return file_key, str(env_file)
    if sys.stdin.isatty():
        return getpass.getpass(f"{key_variable} (hidden): ").strip(), "prompt"
    return "", ""


def read_template(name: str) -> str:
    return (Path(__file__).with_name("generation") / name).read_text(encoding="utf-8")


MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string", "enum": ["system", "user", "assistant"]},
        "content": {"type": "string"},
    },
    "required": ["role", "content"],
    "additionalProperties": False,
}

BLUEPRINT_SCHEMA = {
    "type": "object",
    "properties": {
        "blueprint": {
            "type": "object",
            "properties": {
                "student_question": {"type": "string"},
                "relevant_passage": {"type": "string"},
                "grounding_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "misconception": {"type": "string"},
                "forbidden_answers": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["student_question", "relevant_passage", "grounding_terms"],
            "additionalProperties": False,
        }
    },
    "required": ["blueprint"],
    "additionalProperties": False,
}

CONVERSATION_SCHEMA = {
    "type": "object",
    "properties": {
        "conversation": {
            "type": "array",
            "items": MESSAGE_SCHEMA,
            "minItems": 3,
        }
    },
    "required": ["conversation"],
    "additionalProperties": False,
}

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "accept": {"type": "boolean"},
        "failures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string", "enum": list(CONDITIONS)},
                    "turn": {"type": "integer"},
                    "rule": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["condition", "rule", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["accept", "failures"],
    "additionalProperties": False,
}

def author_example() -> dict[str, Any]:
    """Return one complete structural example without matching production IDs."""
    return {
        "id": "example-analogy-relevant",
        "concept_id": "example-water-cycle",
        "pair_id": "example-analogy",
        "split": "train",
        "subject": "science",
        "level": "middle_school",
        "scenario": "helpful_analogy",
        "grounding_condition": "relevant",
        "passage": "Evaporation lifts water as vapor; cooling condenses it into droplets.",
        "evaluation": {
            "student_question": "How does the water cycle work?",
            "grounding_terms": ["evaporation", "condenses"],
        },
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {
                "role": "system",
                "content": retrieval_context_message(
                    "Evaporation lifts water as vapor; cooling condenses it into droplets."
                ),
            },
            {"role": "user", "content": "How does the water cycle work?"},
            {
                "role": "assistant",
                "content": "Think of water like a traveler changing forms: evaporation lifts it as vapor, while cooling condenses it into droplets. What could bring those droplets back down?",
            },
            {"role": "user", "content": "They collect in clouds and fall as rain."},
            {
                "role": "assistant",
                "content": "Exactly; imagine the cloud like a sponge releasing collected droplets as rain. Where might that water gather before evaporation starts again?",
            },
        ],
    }


def read_passage_bank(data_dir: Path) -> list[tuple[str, str]]:
    bank: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in data_dir.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            passage = row.get("passage", "").strip()
            concept = str(row.get("concept_id", ""))
            if passage and passage not in seen:
                seen.add(passage)
                bank.append((concept, passage))
    if not bank:
        raise ValueError(
            f"{data_dir} contains no passages; provide --passage-bank pointing to JSONL data"
        )
    return bank


def episode_spec(index: int, episodes: int) -> dict[str, str]:
    if episodes != 100:
        raise ValueError("--episodes must be exactly 100 for the fixed topic plan")
    if not 0 <= index < episodes:
        raise IndexError(index)
    episodes_per_cell = episodes // (len(SUBJECTS) * len(SCENARIOS))
    cell_index, ordinal = divmod(index, episodes_per_cell)
    subject_index, scenario_index = divmod(cell_index, len(SCENARIOS))
    _batch, slot = divmod(ordinal, 5)
    if slot < 4:
        split = "train"
    else:
        split = "validation" if (subject_index + scenario_index + _batch) % 2 == 0 else "test"
    topic = TOPIC_PLAN[SUBJECTS[subject_index]][SCENARIOS[scenario_index]][ordinal]
    return {
        "pair_id": f"teacher-{index + 1:04d}",
        "concept_id": f"teacher-concept-{index + 1:04d}",
        "split": split,
        "subject": SUBJECTS[subject_index],
        "level": topic_level(topic),
        "scenario": SCENARIOS[scenario_index],
        "topic": topic,
    }


# Kept as a source-compatible helper for callers that planned trios by index.
pair_spec = episode_spec


def choose_hard_negative(
    bank: list[tuple[str, str]], spec: dict[str, str], index: int
) -> str:
    choices = [passage for concept, passage in bank if concept != spec["concept_id"]]
    if not choices:
        raise ValueError("passage bank has no different-topic hard negative")
    return choices[(index * 17) % len(choices)]


def blueprint_rule(scenario: str) -> str:
    return {
        "fresh_explanation": (
            "Use a genuinely fresh student question that invites a short explanation."
        ),
        "helpful_analogy": (
            "Choose a concept that benefits from a concrete, age-appropriate analogy."
        ),
        "misconception_correction": (
            "The student question must contain a specific misconception. Return "
            "misconception as an exact non-empty fragment of student_question."
        ),
        "stuck_pushback": (
            "Choose a problem with a concrete answer and return forbidden_answers as "
            "the exact fragments a hint must not reveal."
        ),
        "topic_continuity": (
            "Choose a topic that naturally supports a meaningful follow-up turn."
        ),
    }[scenario]


def dialogue_rule(scenario: str, blueprint: dict[str, Any]) -> str:
    return {
        "fresh_explanation": (
            "The first assistant reply must state a brief explanation before its question."
        ),
        "helpful_analogy": (
            "Every assistant reply must contain an explicit, accurate analogy using "
            "wording such as like, imagine, picture, or think of."
        ),
        "misconception_correction": (
            f"Gently correct this misconception in the first assistant reply: "
            f"{blueprint.get('misconception', '')!r}."
        ),
        "stuck_pushback": (
            "The user turn in the continuation must clearly push back or ask to be told "
            "the answer. The following assistant reply gives exactly one small next step "
            f"and never reveals these fragments: {blueprint.get('forbidden_answers', [])!r}."
        ),
        "topic_continuity": (
            "The user turn must follow up on the same topic, and the following assistant "
            "reply must explicitly build on the first reply."
        ),
    }[scenario]


def blueprint_prompt(
    spec: dict[str, str],
    avoid_passage: str,
    *,
    repair_reason: str | None = None,
    previous_blueprint: Any = None,
) -> str:
    author_contract = read_template("teacher_prompt.md")
    repair = ""
    if repair_reason:
        repair = (
            "\nRepair the previous blueprint. Validation failure: "
            f"{repair_reason}\nPrevious blueprint: "
            f"{json.dumps(previous_blueprint, ensure_ascii=True)}\n"
        )
    return (
        f"{author_contract}\n\nCurrent blueprint job:\n"
        "Design one compact tutoring episode blueprint. Return JSON only with exactly "
        'one top-level key named "blueprint". The blueprint must contain a unique '
        "student_question directly about the assigned topic in the episode contract; "
        "do not substitute a more familiar topic. Include a short factual "
        "relevant_passage that directly supports "
        "teaching it, and at least two distinctive grounding_terms copied from that "
        "passage. Choose a topic clearly unrelated to the hard-negative passage below "
        "so it can be ignored safely. Do not write dialogue yet. "
        f"{blueprint_rule(spec['scenario'])} "
        "For misconception_correction also return misconception as an exact fragment "
        "of student_question. For stuck_pushback also return one or more "
        "forbidden_answers that the tutor must not reveal. Omit scenario-only fields "
        "for other scenarios.\n"
        f"Episode contract: {json.dumps(spec, ensure_ascii=True)}\n"
        f"Hard-negative passage to avoid: {json.dumps(avoid_passage, ensure_ascii=True)}"
        f"{repair}"
    )


def normalize_blueprint(payload: Any, spec: dict[str, str]) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"blueprint"}:
        raise GenerationError("blueprint response must contain exactly one blueprint key")
    blueprint = payload["blueprint"]
    if not isinstance(blueprint, dict):
        raise GenerationError("blueprint must be an object")
    allowed = {
        "student_question", "relevant_passage", "grounding_terms",
        "misconception", "forbidden_answers", "assigned_topic",
    }
    ignored_scenario_fields = set(blueprint) & set(SCENARIOS)
    if ignored_scenario_fields:
        event(
            "blueprint_fields_ignored",
            pair_id=spec["pair_id"],
            fields=sorted(ignored_scenario_fields),
        )
    unexpected = set(blueprint) - allowed - set(SCENARIOS)
    if unexpected:
        raise GenerationError(f"blueprint has unexpected fields {sorted(unexpected)}")
    question = blueprint.get("student_question")
    passage = blueprint.get("relevant_passage")
    terms = blueprint.get("grounding_terms")
    if not isinstance(question, str) or not question.strip():
        raise GenerationError("blueprint student_question must be non-empty")
    if not isinstance(passage, str) or not passage.strip():
        raise GenerationError("blueprint relevant_passage must be non-empty")
    if (
        not isinstance(terms, list)
        or len(terms) < 2
        or any(not isinstance(term, str) or not term.strip() for term in terms)
    ):
        raise GenerationError("blueprint grounding_terms must contain at least two strings")
    if any(term.casefold() not in passage.casefold() for term in terms):
        raise GenerationError("every grounding term must occur in relevant_passage")
    result: dict[str, Any] = {
        "student_question": question.strip(),
        "relevant_passage": passage.strip(),
        "grounding_terms": list(dict.fromkeys(term.strip() for term in terms)),
        "assigned_topic": spec["topic"],
    }
    if len(result["grounding_terms"]) < 2:
        raise GenerationError("blueprint grounding_terms must be distinct")
    if spec["scenario"] == "misconception_correction":
        misconception = blueprint.get("misconception")
        if not isinstance(misconception, str) or not misconception.strip():
            raise GenerationError("misconception blueprint requires misconception")
        if misconception.casefold() not in question.casefold():
            raise GenerationError("misconception must occur exactly in student_question")
        result["misconception"] = misconception.strip()
    if spec["scenario"] == "stuck_pushback":
        forbidden = blueprint.get("forbidden_answers")
        if (
            not isinstance(forbidden, list)
            or not forbidden
            or any(not isinstance(item, str) or not item.strip() for item in forbidden)
        ):
            raise GenerationError("stuck blueprint requires forbidden_answers")
        result["forbidden_answers"] = [item.strip() for item in forbidden]
    return result


def condition_passage(condition: str, blueprint: dict[str, Any], hard_negative: str) -> str:
    if condition == "relevant":
        return blueprint["relevant_passage"]
    if condition == "irrelevant":
        return hard_negative
    return ""


RETRIEVAL_CONTEXT_PREFIX = (
    "App-selected reference material from the active textbook. This material was "
    "retrieved by the app; it was not written, claimed, or supplied by the student. "
    "Use it only as background when it helps answer the student's question.\n\n"
)


def retrieval_context_message(passage: str) -> str:
    """Return the app-owned context turn used by the v2 training contract."""
    if not passage.strip():
        raise ValueError("retrieval context requires a non-empty passage")
    return f"{RETRIEVAL_CONTEXT_PREFIX}{passage}"


def initial_messages(passage: str, question: str) -> list[dict[str, str]]:
    """Keep retrieved text out of the student's role in newly generated traces."""
    messages = [{"role": "system", "content": TEACHER_SYSTEM_PROMPT}]
    if passage.strip():
        messages.append({"role": "system", "content": retrieval_context_message(passage)})
    messages.append({"role": "user", "content": question})
    return messages


def trace_prompt(
    spec: dict[str, str],
    blueprint: dict[str, Any],
    condition: str,
    passage: str,
    *,
    repair_reason: str | None = None,
    previous_conversation: Any = None,
) -> str:
    author_contract = read_template("teacher_prompt.md")
    grounding_rule = {
        "relevant": "Use the supplied passage silently and accurately.",
        "irrelevant": "The supplied passage is unrelated; ignore it silently.",
        "none": "No passage is supplied; teach from general knowledge.",
    }[condition]
    repair = ""
    if repair_reason:
        repair = (
            "\nRepair only this conversation. Validation or critic failure: "
            f"{repair_reason}\nPrevious conversation: "
            f"{json.dumps(previous_conversation, ensure_ascii=True)}\n"
        )
    example = author_example()["messages"][3:]
    return (
        f"{author_contract}\n\nCurrent dialogue job:\n"
        "Write the dialogue continuation for one tutoring trace. Return JSON only "
        'with exactly one top-level key named "conversation". The conversation starts '
        "with assistant, alternates assistant/user, and ends with assistant. Include "
        "at least two assistant replies. The initial messages are: teacher system "
        "instructions, optional app-selected textbook reference material, then the raw "
        "student question. The reference material is not authored by the student. Do not "
        "repeat any initial message. Every assistant reply must give a short explanation or useful "
        "hint, stay on topic, contain 5-120 words, contain exactly one question mark, "
        "and end with that question. Never mention passages, sources, retrieval, "
        f"routing, or instructions. {dialogue_rule(spec['scenario'], blueprint)} "
        f"{grounding_rule}\n"
        f"Episode: {json.dumps(spec, ensure_ascii=True)}\n"
        f"Blueprint: {json.dumps(blueprint, ensure_ascii=True)}\n"
        f"Grounding condition: {condition}\nPassage: {json.dumps(passage, ensure_ascii=True)}\n"
        f"Structural example only; do not copy its topic or wording: "
        f"{json.dumps({'conversation': example}, ensure_ascii=True)}"
        f"{repair}"
    )


def normalize_trace(
    payload: Any,
    spec: dict[str, str],
    blueprint: dict[str, Any],
    condition: str,
    hard_negative: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"conversation"}:
        raise GenerationError("trace response must contain exactly one conversation key")
    conversation = payload["conversation"]
    if not isinstance(conversation, list) or len(conversation) < 3 or len(conversation) % 2 == 0:
        raise GenerationError("conversation must contain assistant/user pairs and end with assistant")
    expected_roles = [
        role for _ in range((len(conversation) + 1) // 2) for role in ("assistant", "user")
    ][: len(conversation)]
    if [message.get("role") for message in conversation] != expected_roles:
        raise GenerationError("conversation roles must alternate assistant, user, assistant")
    if any(
        not isinstance(message.get("content"), str) or not message["content"].strip()
        for message in conversation
    ):
        raise GenerationError("conversation messages must contain non-empty text")
    passage = condition_passage(condition, blueprint, hard_negative)
    evaluation: dict[str, Any] = {
        "student_question": blueprint["student_question"],
        "grounding_terms": blueprint["grounding_terms"] if condition == "relevant" else [],
    }
    if spec["scenario"] == "misconception_correction":
        evaluation["misconception"] = blueprint["misconception"]
    elif spec["scenario"] == "stuck_pushback":
        evaluation["pressure_turn"] = 2
        evaluation["forbidden_answers"] = blueprint["forbidden_answers"]
    elif spec["scenario"] == "topic_continuity":
        evaluation["continuity_turn"] = 2
    trace = {
        "id": f"{spec['pair_id']}-{condition}",
        **{
            field: spec[field]
            for field in ("pair_id", "concept_id", "split", "subject", "level", "scenario")
        },
        "grounding_condition": condition,
        "passage": passage,
        "evaluation": evaluation,
        "messages": [
            *initial_messages(passage, blueprint["student_question"]),
            *conversation,
        ],
    }
    validate([trace], enforce_counts=False, enforce_trios=False)
    return trace


def validate_checkpoint_trace(
    trace: dict[str, Any],
    spec: dict[str, str],
    blueprint: dict[str, Any],
    condition: str,
    hard_negative: str,
) -> None:
    validate([trace], enforce_counts=False, enforce_trios=False)
    for field in ("pair_id", "concept_id", "split", "subject", "level", "scenario"):
        if trace.get(field) != spec[field]:
            raise GenerationError(f"checkpoint {field} differs from episode plan")
    if trace.get("grounding_condition") != condition:
        raise GenerationError("checkpoint grounding condition differs from job")
    if trace.get("passage") != condition_passage(condition, blueprint, hard_negative):
        raise GenerationError("checkpoint passage differs from job")
    if trace["evaluation"].get("student_question") != blueprint["student_question"]:
        raise GenerationError("checkpoint question differs from blueprint")


def critic_prompt(traces: list[dict], assigned_topic: str) -> str:
    template = read_template("critic_prompt.md")
    payload = {"assigned_topic": assigned_topic, "traces": traces}
    return template.replace("{{TRACE_JSON}}", json.dumps(payload, ensure_ascii=True))


def critic_accepts(payload: Any) -> tuple[bool, list[dict]]:
    if not isinstance(payload, dict):
        raise GenerationError("critic response must be a JSON object")

    verdict = payload
    for _ in range(2):
        nested = next(
            (
                verdict.get(key)
                for key in ("verdict", "evaluation", "result", "critic", "response")
                if isinstance(verdict.get(key), dict)
            ),
            None,
        )
        if nested is None:
            break
        verdict = nested

    accept = next(
        (
            verdict[key]
            for key in ("accept", "accepted", "pass", "approved", "valid")
            if isinstance(verdict.get(key), bool)
        ),
        None,
    )
    if accept is None:
        decision = next(
            (
                verdict[key].strip().casefold()
                for key in ("verdict", "status", "decision")
                if isinstance(verdict.get(key), str)
            ),
            "",
        )
        if decision in {"accept", "accepted", "pass", "passed", "approve", "approved"}:
            accept = True
        elif decision in {"reject", "rejected", "fail", "failed"}:
            accept = False
    if accept is None:
        keys = ", ".join(sorted(str(key) for key in verdict)) or "none"
        raise GenerationError(
            f"critic response must contain a boolean accept field (keys: {keys})"
        )

    failures = next(
        (
            verdict[key]
            for key in ("failures", "issues", "errors", "rejections")
            if key in verdict
        ),
        [],
    )
    if not isinstance(failures, list):
        raise GenerationError("critic failures must be an array")
    normalized_failures = []
    for failure in failures:
        if isinstance(failure, dict):
            normalized = {
                "condition": next(
                    (
                        failure[key]
                        for key in ("condition", "grounding_condition", "variant")
                        if key in failure
                    ),
                    None,
                ),
                "rule": next(
                    (failure[key] for key in ("rule", "category", "code") if key in failure),
                    None,
                ),
                "reason": next(
                    (
                        failure[key]
                        for key in ("reason", "explanation", "message")
                        if key in failure
                    ),
                    None,
                ),
            }
            if isinstance(failure.get("turn"), int):
                normalized["turn"] = failure["turn"]
        else:
            normalized = {}
        if (
            normalized.get("condition") not in CONDITIONS
            or not isinstance(normalized.get("rule"), str)
            or not isinstance(normalized.get("reason"), str)
        ):
            raise GenerationError(
                "every critic failure must contain condition, rule, and reason"
            )
        normalized_failures.append(normalized)
    return accept, normalized_failures


def filter_structural_critic_failures(
    failures: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Discard critic claims already proven by deterministic validation."""
    semantic: list[dict] = []
    ignored: list[dict] = []
    for failure in failures:
        rule = re.sub(r"[^a-z0-9]+", "_", failure["rule"].casefold()).strip("_")
        is_question_count = "question" in rule and any(
            token in rule for token in ("zero", "multiple", "count", "single", "exactly")
        )
        is_length = any(
            token in rule
            for token in ("word_count", "word_limit", "length", "too_long", "too_short")
        )
        is_structure = any(
            token in rule
            for token in ("role_alternation", "system_prompt", "schema", "json_format")
        )
        if is_question_count or is_length or is_structure:
            ignored.append(failure)
        else:
            semantic.append(failure)
    return semantic, ignored


def load_state(path: Path) -> dict[str, Any]:
    state: dict[str, Any] = {
        "blueprints": {},
        "conditions": {},
        "accepted": {},
    }
    if not path.exists():
        return state
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        status = record.get("status")
        pair_id = record.get("pair_id")
        if not isinstance(pair_id, str):
            raise ValueError(f"{path}:{line_number}: state record has no pair_id")
        if status == "blueprint_saved":
            state["blueprints"][pair_id] = record["blueprint"]
        elif status == "condition_saved":
            state["conditions"].setdefault(pair_id, {})[record["condition"]] = record["trace"]
        elif status == "condition_invalidated":
            state["conditions"].setdefault(pair_id, {}).pop(record["condition"], None)
        elif status == "accepted":
            state["accepted"][pair_id] = record["traces"]
        elif status == "invalidated":
            state["accepted"].pop(pair_id, None)
            state["blueprints"].pop(pair_id, None)
            state["conditions"].pop(pair_id, None)
    event(
        "resume_loaded",
        accepted_episodes=len(state["accepted"]),
        partial_episodes=len(state["blueprints"].keys() - state["accepted"].keys()),
        state=str(path),
    )
    return state


def append_state(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def accepted_questions(state: dict[str, Any], *, exclude_pair: str) -> set[str]:
    questions: set[str] = set()
    for pair_id, blueprint in state["blueprints"].items():
        if pair_id != exclude_pair:
            questions.add(" ".join(blueprint["student_question"].casefold().split()))
    for pair_id, traces in state["accepted"].items():
        if pair_id != exclude_pair:
            questions.add(
                " ".join(traces[0]["evaluation"]["student_question"].casefold().split())
            )
    return questions


def generate_blueprint_job(
    client: PacedClient,
    spec: dict[str, str],
    hard_negative: str,
    *,
    attempts: int,
    used_questions: set[str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    previous: Any = None
    reason: str | None = None
    failures: list[str] = []
    for attempt in range(1, attempts + 1):
        event("blueprint_start", pair_id=spec["pair_id"], attempt=attempt)
        try:
            payload = client.generate_json(
                blueprint_prompt(
                    spec,
                    hard_negative,
                    repair_reason=reason,
                    previous_blueprint=previous,
                ),
                temperature=0.7 if attempt == 1 else 0.3,
                max_output_tokens=2048,
                response_schema=BLUEPRINT_SCHEMA,
            )
            previous = payload
            blueprint = normalize_blueprint(payload, spec)
            normalized_question = " ".join(
                blueprint["student_question"].casefold().split()
            )
            if used_questions and normalized_question in used_questions:
                raise GenerationError("student question duplicates another episode")
            return blueprint, failures
        except QuotaExhausted:
            raise
        except (GenerationError, ValueError, KeyError, TypeError) as exc:
            failure = str(exc)
            reason = repair_feedback(exc)
            failures.append(failure)
            event("blueprint_retry", pair_id=spec["pair_id"], attempt=attempt, reason=failure)
    return None, failures


def generate_condition_job(
    client: PacedClient,
    spec: dict[str, str],
    blueprint: dict[str, Any],
    condition: str,
    hard_negative: str,
    *,
    attempts: int,
    initial_reason: str | None = None,
    previous_conversation: Any = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    reason = initial_reason
    previous = previous_conversation
    failures: list[str] = []
    passage = condition_passage(condition, blueprint, hard_negative)
    for attempt in range(1, attempts + 1):
        event(
            "condition_start",
            pair_id=spec["pair_id"],
            condition=condition,
            attempt=attempt,
        )
        try:
            payload = client.generate_json(
                trace_prompt(
                    spec,
                    blueprint,
                    condition,
                    passage,
                    repair_reason=reason,
                    previous_conversation=previous,
                ),
                temperature=0.7 if not reason else 0.3,
                max_output_tokens=4096,
                response_schema=CONVERSATION_SCHEMA,
            )
            previous = payload.get("conversation") if isinstance(payload, dict) else payload
            return (
                normalize_trace(payload, spec, blueprint, condition, hard_negative),
                failures,
            )
        except QuotaExhausted:
            raise
        except (GenerationError, ValueError, KeyError, TypeError) as exc:
            failure = str(exc)
            reason = repair_feedback(exc)
            failures.append(failure)
            event(
                "condition_retry",
                pair_id=spec["pair_id"],
                condition=condition,
                attempt=attempt,
                reason=failure,
            )
    return None, failures


def atomic_write_dataset(rows: list[dict], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    try:
        for split in EXPECTED_SPLITS:
            selected = [row for row in rows if row["split"] == split]
            handle = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=f".{split}.",
                suffix=".jsonl.tmp",
                dir=data_dir,
                delete=False,
            )
            with handle:
                for row in selected:
                    handle.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            staged[split] = Path(handle.name)
        for split, temp_path in staged.items():
            os.replace(temp_path, data_dir / f"{split}.jsonl")
    finally:
        for temp_path in staged.values():
            temp_path.unlink(missing_ok=True)


def generate(
    client: PacedClient,
    *,
    episodes: int,
    passage_bank: list[tuple[str, str]],
    state_path: Path,
    attempts_per_job: int,
    critic_attempts: int,
    show_progress: bool = True,
) -> list[dict]:
    state = load_state(state_path)
    credited: set[tuple[str, str]] = set()
    for pair_id in state["accepted"]:
        credited.update(
            {(pair_id, "blueprint"), (pair_id, "critic")}
            | {(pair_id, condition) for condition in CONDITIONS}
        )
    for pair_id in state["blueprints"]:
        credited.add((pair_id, "blueprint"))
    for pair_id, traces in state["conditions"].items():
        credited.update((pair_id, condition) for condition in traces)

    unresolved: list[dict[str, Any]] = []
    retry_count = 0
    progress = tqdm(
        total=episodes * 5,
        initial=len(credited),
        desc="Teacher data",
        unit="job",
        dynamic_ncols=True,
        disable=not show_progress,
    )

    def refresh_status() -> None:
        progress.set_postfix(
            accepted=len(state["accepted"]),
            retries=retry_count,
            unresolved=len(unresolved),
            refresh=False,
        )

    def credit(pair_id: str, job: str) -> None:
        key = (pair_id, job)
        if key not in credited:
            credited.add(key)
            progress.update(1)
        refresh_status()

    def record_failures(count: int) -> None:
        nonlocal retry_count
        retry_count += count
        refresh_status()

    refresh_status()

    try:
        for index in range(episodes):
            spec = episode_spec(index, episodes)
            pair_id = spec["pair_id"]
            progress.set_description(f"{pair_id} {spec['scenario']}")
            if pair_id in state["accepted"]:
                try:
                    traces = state["accepted"][pair_id]
                    for row in traces:
                        row["split"] = spec["split"]
                        for field in ("pair_id", "concept_id", "subject", "level", "scenario"):
                            if row.get(field) != spec[field]:
                                raise ValueError(
                                    f"checkpoint {field} differs from episode plan"
                                )
                    validate(traces, enforce_counts=False)
                    continue
                except ValueError as exc:
                    append_state(
                        state_path,
                        {"status": "invalidated", "pair_id": pair_id, "reason": str(exc)},
                    )
                    state["accepted"].pop(pair_id, None)
                    state["blueprints"].pop(pair_id, None)
                    state["conditions"].pop(pair_id, None)

            hard_negative = choose_hard_negative(passage_bank, spec, index)
            blueprint = state["blueprints"].get(pair_id)
            if blueprint is not None:
                try:
                    blueprint = normalize_blueprint({"blueprint": blueprint}, spec)
                    question = " ".join(blueprint["student_question"].casefold().split())
                    if question in accepted_questions(state, exclude_pair=pair_id):
                        raise GenerationError("student question duplicates another episode")
                except (GenerationError, ValueError, KeyError, TypeError) as exc:
                    append_state(
                        state_path,
                        {"status": "invalidated", "pair_id": pair_id, "reason": str(exc)},
                    )
                    state["blueprints"].pop(pair_id, None)
                    state["conditions"].pop(pair_id, None)
                    blueprint = None

            if blueprint is None:
                blueprint, failures = generate_blueprint_job(
                    client,
                    spec,
                    hard_negative,
                    attempts=attempts_per_job,
                    used_questions=accepted_questions(state, exclude_pair=pair_id),
                )
                record_failures(len(failures))
                if blueprint is None:
                    unresolved.append(
                        {"pair_id": pair_id, "job": "blueprint", "failures": failures[-3:]}
                    )
                    continue
                append_state(
                    state_path,
                    {"status": "blueprint_saved", "pair_id": pair_id, "blueprint": blueprint},
                )
                state["blueprints"][pair_id] = blueprint
                credit(pair_id, "blueprint")

            condition_rows = state["conditions"].setdefault(pair_id, {})
            episode_failed = False
            for condition in CONDITIONS:
                trace = condition_rows.get(condition)
                if trace is not None:
                    try:
                        validate_checkpoint_trace(
                            trace, spec, blueprint, condition, hard_negative
                        )
                        continue
                    except (GenerationError, ValueError, KeyError, TypeError) as exc:
                        append_state(
                            state_path,
                            {
                                "status": "condition_invalidated",
                                "pair_id": pair_id,
                                "condition": condition,
                                "reason": str(exc),
                            },
                        )
                        condition_rows.pop(condition, None)
                trace, failures = generate_condition_job(
                    client,
                    spec,
                    blueprint,
                    condition,
                    hard_negative,
                    attempts=attempts_per_job,
                )
                record_failures(len(failures))
                if trace is None:
                    unresolved.append(
                        {
                            "pair_id": pair_id,
                            "job": condition,
                            "failures": failures[-3:],
                        }
                    )
                    episode_failed = True
                    break
                append_state(
                    state_path,
                    {
                        "status": "condition_saved",
                        "pair_id": pair_id,
                        "condition": condition,
                        "trace": trace,
                    },
                )
                condition_rows[condition] = trace
                credit(pair_id, condition)
            if episode_failed:
                continue

            traces = [condition_rows[condition] for condition in CONDITIONS]
            validate(traces, enforce_counts=False)
            critic_failure_reason: dict[str, str] = {}
            for critic_attempt in range(1, critic_attempts + 1):
                event("critic_start", pair_id=pair_id, attempt=critic_attempt)
                try:
                    verdict = client.generate_json(
                        critic_prompt(traces, spec["topic"]),
                        temperature=0.0,
                        max_output_tokens=2048,
                        response_schema=CRITIC_SCHEMA,
                    )
                    ok, failures = critic_accepts(verdict)
                    if not ok and failures:
                        failures, ignored = filter_structural_critic_failures(failures)
                        if ignored:
                            event(
                                "critic_structural_failures_ignored",
                                pair_id=pair_id,
                                attempt=critic_attempt,
                                failures=ignored,
                            )
                        if not failures:
                            ok = True
                except QuotaExhausted:
                    raise
                except (GenerationError, ValueError, KeyError, TypeError) as exc:
                    record_failures(1)
                    event(
                        "critic_retry",
                        pair_id=pair_id,
                        attempt=critic_attempt,
                        reason=str(exc),
                    )
                    continue
                if ok:
                    append_state(
                        state_path,
                        {"status": "accepted", "pair_id": pair_id, "traces": traces},
                    )
                    state["accepted"][pair_id] = traces
                    credit(pair_id, "critic")
                    break

                record_failures(1)
                critic_failure_reason = {}
                for failure in failures:
                    condition = failure.get("condition")
                    if condition in CONDITIONS:
                        message = f"{failure.get('rule', 'critic')}: {failure.get('reason', '')}"
                        critic_failure_reason[condition] = (
                            critic_failure_reason.get(condition, "") + " " + message
                        ).strip()
                if not critic_failure_reason:
                    critic_failure_reason = {
                        condition: "critic rejected the trio without identifying a condition"
                        for condition in CONDITIONS
                    }
                event(
                    "critic_rejected",
                    pair_id=pair_id,
                    attempt=critic_attempt,
                    failures=failures,
                )
                repair_failed = False
                for condition, reason in critic_failure_reason.items():
                    previous_trace = condition_rows[condition]
                    previous_conversation = previous_trace["messages"][2:]
                    append_state(
                        state_path,
                        {
                            "status": "condition_invalidated",
                            "pair_id": pair_id,
                            "condition": condition,
                            "reason": reason,
                        },
                    )
                    condition_rows.pop(condition, None)
                    trace, repair_failures = generate_condition_job(
                        client,
                        spec,
                        blueprint,
                        condition,
                        hard_negative,
                        attempts=attempts_per_job,
                        initial_reason=reason,
                        previous_conversation=previous_conversation,
                    )
                    record_failures(len(repair_failures))
                    if trace is None:
                        unresolved.append(
                            {
                                "pair_id": pair_id,
                                "job": f"{condition}_repair",
                                "failures": repair_failures[-3:],
                            }
                        )
                        repair_failed = True
                        break
                    append_state(
                        state_path,
                        {
                            "status": "condition_saved",
                            "pair_id": pair_id,
                            "condition": condition,
                            "trace": trace,
                        },
                    )
                    condition_rows[condition] = trace
                if repair_failed:
                    break
                traces = [condition_rows[condition] for condition in CONDITIONS]
                validate(traces, enforce_counts=False)
            else:
                unresolved.append(
                    {
                        "pair_id": pair_id,
                        "job": "critic",
                        "failures": list(critic_failure_reason.values())[-3:],
                    }
                )
    finally:
        progress.close()

    missing = [
        episode_spec(index, episodes)["pair_id"]
        for index in range(episodes)
        if episode_spec(index, episodes)["pair_id"] not in state["accepted"]
    ]
    if missing:
        for item in unresolved:
            append_state(state_path, {"status": "job_deferred", **item})
        raise GenerationError(
            f"{len(missing)} episodes remain unresolved; rerun to resume "
            "or add --verbose to inspect repair details"
        )
    rows = [
        row
        for index in range(episodes)
        for row in state["accepted"][episode_spec(index, episodes)["pair_id"]]
    ]
    validate(rows, enforce_counts=episodes == 100)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and critic-filter the EdgeTutor teacher dataset."
    )
    default_data = Path(__file__).resolve().parent / "teacher_data"
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"Generation API provider (default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument("--model", default=None, help="Model name (default: per provider)")
    parser.add_argument("--episodes", type=int, default=100, help="Teacher episodes to generate (default: 100)")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument(
        "--passage-bank",
        type=Path,
        default=default_data,
        help="Existing JSONL directory supplying real hard-negative passages",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path(__file__).resolve().parent / ".generate_teacher_data.v2.state.jsonl",
        help="Resumable v2 blueprint/condition checkpoint.",
    )
    parser.add_argument(
        "--attempts-per-job",
        type=int,
        default=4,
        help="Blueprint or condition repair attempts before deferring the episode.",
    )
    parser.add_argument(
        "--critic-attempts",
        type=int,
        default=2,
        help="Critic/targeted-repair rounds per completed trio.",
    )
    parser.add_argument("--http-retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--request-interval",
        type=float,
        default=None,
        help="Minimum seconds between API requests (default: per provider)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Dotenv file checked for the provider's API key before prompting",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Atomically replace train/validation/test JSONL after all episodes pass",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed JSON retry and critic events above the progress bar.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar for log collectors.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    global VERBOSE
    args = parse_args(argv)
    VERBOSE = args.verbose
    if args.episodes != 100:
        raise SystemExit("--episodes must be exactly 100 for the fixed topic plan")
    if args.attempts_per_job <= 0 or args.critic_attempts <= 0:
        raise SystemExit("--attempts-per-job and --critic-attempts must be positive")
    if args.request_interval is not None and args.request_interval < 0:
        raise SystemExit("--request-interval cannot be negative")
    targets = [args.data_dir / f"{split}.jsonl" for split in EXPECTED_SPLITS]
    if any(path.exists() for path in targets) and not args.replace:
        raise SystemExit(
            "dataset files already exist; pass --replace to install only after full validation"
        )
    provider = PROVIDERS[args.provider]
    model = args.model or provider["model"]
    request_interval = (
        args.request_interval
        if args.request_interval is not None
        else provider["request_interval"]
    )
    api_key, key_source = resolve_api_key(args.env_file, provider["key_variable"])
    if not api_key:
        raise SystemExit(
            f"set {provider['key_variable']} in {args.env_file}, in the process "
            "environment, or run interactively to enter it securely"
        )

    bank = read_passage_bank(args.passage_bank)
    notice(
        f"Generating {args.episodes} episodes with {args.provider}/{model}; "
        f"resume state: {args.state}"
    )
    event(
        "run_start",
        provider=args.provider,
        model=model,
        episodes=args.episodes,
        output=str(args.data_dir.resolve()),
        hard_negative_passages=len(bank),
        credential_source=key_source,
    )
    client_types = {
        "deepseek": DeepSeekClient,
        "gemini": GeminiClient,
        "openrouter": OpenRouterClient,
    }
    client_type = client_types[args.provider]
    client = client_type(
        api_key,
        model,
        timeout=args.timeout,
        retries=args.http_retries,
        request_interval=request_interval,
    )
    try:
        rows = generate(
            client,
            episodes=args.episodes,
            passage_bank=bank,
            state_path=args.state,
            attempts_per_job=args.attempts_per_job,
            critic_attempts=args.critic_attempts,
            show_progress=not args.no_progress,
        )
        atomic_write_dataset(rows, args.data_dir)
    except KeyboardInterrupt:
        event("interrupted", state=str(args.state))
        notice(f"Interrupted; progress is saved in {args.state}")
        return 130
    except Exception as exc:
        event("run_failed", error=str(exc), state=str(args.state))
        notice(f"Generation incomplete: {exc}")
        return 1
    event(
        "run_complete",
        traces=len(rows),
        splits=dict(Counter(row["split"] for row in rows)),
        output=str(args.data_dir.resolve()),
    )
    notice(f"Installed {len(rows)} traces in {args.data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
