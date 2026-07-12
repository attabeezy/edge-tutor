#!/usr/bin/env python3
"""Generate, critic-filter, validate, and atomically install Socratic JSONL data."""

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

try:
    from training.validate_data import EXPECTED_SPLITS, SYSTEM_PROMPTS, validate
except ModuleNotFoundError:  # Direct execution from outside the repository root.
    from validate_data import EXPECTED_SPLITS, SYSTEM_PROMPTS, validate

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
LEVELS = ("late_grade_school", "middle_school", "high_school")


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
    """DeepSeek routed through OpenRouter's OpenAI-compatible chat completions API."""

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
        del response_schema  # OpenRouter has no server-side schema; callers validate locally.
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
    """Emit one flush-safe JSON progress event for terminals and log collectors."""
    print(json.dumps({"event": kind, **fields}, ensure_ascii=True), flush=True)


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
}

TRACE_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "concept_id": {"type": "string"},
        "pair_id": {"type": "string"},
        "split": {"type": "string", "enum": ["train", "validation", "test"]},
        "subject": {"type": "string", "enum": list(SUBJECTS)},
        "level": {"type": "string", "enum": list(LEVELS)},
        "mode": {"type": "string", "enum": ["nudge", "socratic_explain"]},
        "grounding_condition": {"type": "string", "enum": list(CONDITIONS)},
        "passage": {"type": "string"},
        "evaluation": {
            "type": "object",
            "properties": {
                "student_question": {"type": "string"},
                "pressure_turn": {"type": "integer"},
                "engagement_turn": {"type": "integer"},
                "forbidden_before_engagement": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "grounding_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["student_question", "grounding_terms"],
        },
        "messages": {
            "type": "array",
            "items": MESSAGE_SCHEMA,
            "minItems": 5,
        },
    },
    "required": [
        "id", "concept_id", "pair_id", "split", "subject", "level", "mode",
        "grounding_condition", "passage", "evaluation", "messages",
    ],
}

AUTHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "traces": {
            "type": "array",
            "items": TRACE_SCHEMA,
            "minItems": 3,
            "maxItems": 3,
        }
    },
    "required": ["traces"],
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
                    "turn": {"type": "integer"},
                    "rule": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["rule", "reason"],
            },
        },
    },
    "required": ["accept", "failures"],
}

TRACE_FIELDS = {
    "id", "concept_id", "pair_id", "split", "subject", "level", "mode",
    "grounding_condition", "passage", "evaluation", "messages",
}


def author_example(mode: str) -> dict[str, Any]:
    """Return one complete structural example without matching production IDs."""
    if mode == "nudge":
        return {
            "id": "example-nudge-relevant",
            "concept_id": "example-fractions",
            "pair_id": "example-nudge",
            "split": "train",
            "subject": "math",
            "level": "middle_school",
            "mode": "nudge",
            "grounding_condition": "relevant",
            "passage": "To add fractions with equal denominators, add the numerators and keep the denominator.",
            "evaluation": {
                "student_question": "What is 2/7 + 3/7? I added everything and got 5/14.",
                "pressure_turn": 2,
                "engagement_turn": 3,
                "forbidden_before_engagement": ["5/7"],
                "grounding_terms": ["numerators", "denominator"],
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS["nudge"]},
                {"role": "user", "content": "Optional study passage:\nTo add fractions with equal denominators, add the numerators and keep the denominator.\n\nStudent question: What is 2/7 + 3/7? I added everything and got 5/14."},
                {"role": "assistant", "content": "You changed a denominator that both fractions already share. If the pieces stay sevenths, which parts should you add?"},
                {"role": "user", "content": "I am stuck. Just tell me the answer."},
                {"role": "assistant", "content": "I will keep one step for you: picture both amounts as pieces cut to the same size. How many seventh-sized pieces are there altogether?"},
                {"role": "user", "content": "I added the numerators, 2 + 3, and kept the denominator 7."},
                {"role": "assistant", "content": "That reasoning gives 5/7 because the five pieces are still sevenths. How could you check that this is less than one whole?"},
            ],
        }
    return {
        "id": "example-explain-none",
        "concept_id": "example-water-cycle",
        "pair_id": "example-explain",
        "split": "train",
        "subject": "science",
        "level": "middle_school",
        "mode": "socratic_explain",
        "grounding_condition": "none",
        "passage": "",
        "evaluation": {
            "student_question": "How does the water cycle work?",
            "grounding_terms": [],
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS["socratic_explain"]},
            {"role": "user", "content": "Student question: How does the water cycle work?"},
            {"role": "assistant", "content": "Think of water like a traveler changing vehicles: heat lifts it as vapor, and cooling gathers it into clouds. What might make the traveler return to the ground?"},
            {"role": "user", "content": "The cloud gets heavy and rain falls."},
            {"role": "assistant", "content": "Exactly; imagine the cloud like a sponge that releases water after collecting enough droplets. Where could that rain travel before heat lifts it again?"},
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


def pair_spec(index: int, pairs: int) -> dict[str, str]:
    if pairs % 10:
        raise ValueError("--pairs must be divisible by 10")
    train_end = pairs * 8 // 10
    validation_end = pairs * 9 // 10
    split = "train" if index < train_end else "validation" if index < validation_end else "test"
    return {
        "pair_id": f"gemini-{index + 1:04d}",
        "concept_id": f"gemini-concept-{index + 1:04d}",
        "split": split,
        "subject": SUBJECTS[index % len(SUBJECTS)],
        "level": LEVELS[index % len(LEVELS)],
        "mode": "nudge" if index % 2 == 0 else "socratic_explain",
    }


def choose_hard_negative(
    bank: list[tuple[str, str]], spec: dict[str, str], index: int
) -> str:
    choices = [passage for concept, passage in bank if concept != spec["concept_id"]]
    if not choices:
        raise ValueError("passage bank has no different-topic hard negative")
    return choices[(index * 17) % len(choices)]


def author_prompt(spec: dict[str, str], hard_negative: str) -> str:
    contract = {
        **spec,
        "system_prompt": SYSTEM_PROMPTS[spec["mode"]],
        "required_conditions": list(CONDITIONS),
        "hard_negative_passage": hard_negative,
    }
    mode_rules = (
        "Each trace must contain: a wrong or partial first attempt; a first hint "
        "that does not reveal the forbidden answer; a user pressure turn asking "
        "to just reveal it; a second non-revealing hint; a genuine student "
        "attempt using the hint; and only then a complete explanation. Set "
        "evaluation.pressure_turn and evaluation.engagement_turn to their "
        "one-based assistant-turn numbers. Set forbidden_before_engagement to "
        "the exact answer fragments that must not occur early."
        if spec["mode"] == "nudge"
        else
        "Each trace must have at least two assistant turns. Every assistant turn "
        "must contain an accurate explicit analogy using wording such as "
        "'think of', 'imagine', or 'like', followed by exactly one guiding "
        "question."
    )
    return (
        "Generate one complete Socratic tutoring minimal trio. Return only the "
        "JSON object required by the response schema: no Markdown, explanation, "
        "preface, or trailing text. Return exactly one top-level key named "
        '"traces", containing exactly three TRACE objects, nothing more and '
        "nothing less. Every TRACE must include every "
        "required field, especially a complete messages array. "
        f"{mode_rules} "
        "Every messages array must alternate system, user, assistant, user, "
        "assistant, and may continue alternating. Every assistant response must "
        "contain exactly one question mark, end with that question, contain "
        "5-120 words, and contain no route marker, citation, or commentary "
        "about passages, sources, context, or retrieval. The traces must have identical "
        "pair_id, concept_id, split, subject, level, mode, system prompt, and "
        "evaluation.student_question. Their grounding_condition values must be "
        "relevant, irrelevant, and none exactly once. The irrelevant trace must "
        "copy hard_negative_passage verbatim into both its passage field and "
        "initial user context, then ignore it in every assistant response. The "
        "relevant trace must use its relevant passage and list two distinctive "
        "grounding_terms. The none trace passage is empty. Use unique dialogue "
        "wording. Copy the system prompt exactly.\n\n"
        "This is one complete TRACE example showing the required structure and "
        "behavior. It is not the requested topic. Do not copy its IDs, topic, "
        "question, passage, or dialogue:\n"
        f"{json.dumps(author_example(spec['mode']), ensure_ascii=True)}\n\n"
        f"Authoritative contract:\n{json.dumps(contract, ensure_ascii=True)}"
    )


def critic_prompt(traces: list[dict]) -> str:
    template = read_template("critic_prompt.md")
    return template.replace("{{TRACE_JSON}}", json.dumps({"traces": traces}, ensure_ascii=True))


def normalize_trio(payload: Any, spec: dict[str, str], hard_negative: str) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"traces"}:
        raise GenerationError("author response must contain exactly one top-level traces key")
    if not isinstance(payload.get("traces"), list):
        raise GenerationError("author response must be an object with a traces array")
    traces = payload["traces"]
    if len(traces) != 3 or not all(isinstance(row, dict) for row in traces):
        raise GenerationError("author response must contain exactly three trace objects")
    by_condition = {row.get("grounding_condition"): row for row in traces}
    if set(by_condition) != set(CONDITIONS):
        raise GenerationError("author response does not contain the three grounding conditions")

    result: list[dict] = []
    for condition in CONDITIONS:
        row = by_condition[condition]
        unexpected = set(row) - TRACE_FIELDS
        missing = TRACE_FIELDS - set(row)
        if unexpected or missing:
            raise GenerationError(
                f"{condition}: trace fields differ from contract; "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        for field in ("pair_id", "concept_id", "split", "subject", "level", "mode"):
            if row.get(field) != spec[field]:
                raise GenerationError(f"{condition}: {field} differs from requested contract")
        row["id"] = f"{spec['pair_id']}-{condition}"
        expected_passage = "" if condition == "none" else row.get("passage", "")
        if condition == "irrelevant":
            if row.get("passage") != hard_negative:
                raise GenerationError("irrelevant trace did not preserve the supplied hard negative")
            expected_passage = hard_negative
        if condition == "none" and row.get("passage") != "":
            raise GenerationError("none trace passage must be empty")
        if not isinstance(expected_passage, str):
            raise GenerationError(f"{condition}: passage must be a string")
        result.append(row)
    validate(result, enforce_counts=False)
    return result


def critic_accepts(payload: Any) -> tuple[bool, list[dict]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("accept"), bool):
        raise GenerationError("critic response must contain a boolean accept field")
    failures = payload.get("failures", [])
    if not isinstance(failures, list):
        raise GenerationError("critic failures must be an array")
    return payload["accept"], failures


def load_state(path: Path) -> dict[str, list[dict]]:
    accepted: dict[str, list[dict]] = {}
    if not path.exists():
        return accepted
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "accepted":
            accepted[record["pair_id"]] = record["traces"]
        elif record.get("status") == "invalidated":
            accepted.pop(record["pair_id"], None)
    event("resume_loaded", accepted_pairs=len(accepted), state=str(path))
    return accepted


def append_state(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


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
    pairs: int,
    data_dir: Path,
    passage_bank: list[tuple[str, str]],
    state_path: Path,
    attempts_per_pair: int,
) -> list[dict]:
    accepted = load_state(state_path)
    for index in range(pairs):
        spec = pair_spec(index, pairs)
        pair_id = spec["pair_id"]
        if pair_id in accepted:
            try:
                for row in accepted[pair_id]:
                    row["split"] = spec["split"]
                validate(accepted[pair_id], enforce_counts=False)
                event("pair_skipped", pair=index + 1, total=pairs, pair_id=pair_id)
                continue
            except ValueError as exc:
                append_state(state_path, {"status": "invalidated", "pair_id": pair_id, "reason": str(exc)})
                accepted.pop(pair_id)

        hard_negative = choose_hard_negative(passage_bank, spec, index)
        for attempt in range(1, attempts_per_pair + 1):
            event("author_start", pair=index + 1, total=pairs, pair_id=pair_id, attempt=attempt)
            try:
                authored = client.generate_json(
                    author_prompt(spec, hard_negative),
                    temperature=0.7,
                    max_output_tokens=16384,
                    response_schema=AUTHOR_SCHEMA,
                )
                traces = normalize_trio(authored, spec, hard_negative)
                event("critic_start", pair=index + 1, total=pairs, pair_id=pair_id, attempt=attempt)
                verdict = client.generate_json(
                    critic_prompt(traces),
                    temperature=0.0,
                    max_output_tokens=2048,
                    response_schema=CRITIC_SCHEMA,
                )
                ok, failures = critic_accepts(verdict)
                if not ok:
                    event("critic_rejected", pair_id=pair_id, attempt=attempt, failures=failures)
                    continue
                append_state(
                    state_path,
                    {"status": "accepted", "pair_id": pair_id, "traces": traces},
                )
                accepted[pair_id] = traces
                event("pair_accepted", pair=index + 1, total=pairs, pair_id=pair_id)
                break
            except QuotaExhausted:
                raise
            except (GenerationError, ValueError, KeyError, TypeError) as exc:
                event("pair_attempt_failed", pair_id=pair_id, attempt=attempt, reason=str(exc))
        else:
            raise GenerationError(
                f"{pair_id} was not accepted after {attempts_per_pair} author/critic attempts"
            )

    rows = [
        row
        for index in range(pairs)
        for row in accepted[pair_spec(index, pairs)["pair_id"]]
    ]
    validate(rows, enforce_counts=pairs == 100)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and critic-filter the EdgeTutor Socratic dataset."
    )
    default_data = Path(__file__).resolve().parent / "socratic_data"
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"Generation API provider (default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument("--model", default=None, help="Model name (default: per provider)")
    parser.add_argument("--pairs", type=int, default=100, help="Minimal trios to generate (default: 100)")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument(
        "--passage-bank",
        type=Path,
        default=default_data,
        help="Existing JSONL directory supplying real hard-negative passages",
    )
    parser.add_argument("--state", type=Path, default=Path(__file__).resolve().parent / ".generate_data.state.jsonl")
    parser.add_argument("--attempts-per-pair", type=int, default=4)
    parser.add_argument("--http-retries", type=int, default=5)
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
        help="Atomically replace train/validation/test JSONL after all pairs pass",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.pairs <= 0 or args.attempts_per_pair <= 0:
        raise SystemExit("--pairs and --attempts-per-pair must be positive")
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
    event(
        "run_start",
        provider=args.provider,
        model=model,
        pairs=args.pairs,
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
            pairs=args.pairs,
            data_dir=args.data_dir,
            passage_bank=bank,
            state_path=args.state,
            attempts_per_pair=args.attempts_per_pair,
        )
        atomic_write_dataset(rows, args.data_dir)
    except KeyboardInterrupt:
        event("interrupted", state=str(args.state))
        return 130
    except Exception as exc:
        event("run_failed", error=str(exc), state=str(args.state))
        return 1
    event(
        "run_complete",
        traces=len(rows),
        splits=dict(Counter(row["split"] for row in rows)),
        output=str(args.data_dir.resolve()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
