from __future__ import annotations

import copy
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "src" / "edge_tutor" / "training"
DATA_DIR = ROOT / "data" / "teacher"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_static_teacher_dataset_validates():
    validator = load_module("teacher_validator", TRAINING_DIR / "validate_data.py")
    checked_in = validator.read_rows(DATA_DIR)

    assert len(checked_in) == 300
    validator.validate(checked_in)
    for evaluation_name in ("teacher_eval.jsonl", "teacher_regressions.jsonl"):
        validator.validate_held_out_separation(checked_in, DATA_DIR / evaluation_name)
    sample = validator.review_sample(checked_in)
    assert len(sample) == 60
    assert set(Counter((row["subject"], row["scenario"]) for row in sample).values()) == {3}
    assert Counter(row["split"] for row in checked_in) == validator.EXPECTED_SPLITS
    assert Counter(row["grounding_condition"] for row in checked_in) == {
        "relevant": 100, "irrelevant": 100, "none": 100,
    }
    assert set(Counter(row["scenario"] for row in checked_in).values()) == {60}
    assert set(Counter((row["subject"], row["scenario"]) for row in checked_in).values()) == {15}
    assert not any("mode" in row for row in checked_in)


def _scenario_trace(validator, scenario: str) -> dict:
    question = "How does evaporation work?"
    evaluation = {"student_question": question, "grounding_terms": ["liquid", "vapor"]}
    messages = [
        {"role": "system", "content": validator.TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Optional study passage:\nWater changes from liquid to vapor.\n\nStudent question: {question}"},
        {"role": "assistant", "content": "Evaporation changes liquid water into vapor. What supplies the needed energy?"},
        {"role": "user", "content": "Heat supplies the energy."},
        {"role": "assistant", "content": "Yes, added heat lets more particles escape. Where might that happen naturally?"},
    ]
    if scenario == "helpful_analogy":
        messages[2]["content"] = "Think of particles like runners gaining energy to leave a crowd. What helps them escape?"
        messages[4]["content"] = "Imagine heat like a starting signal that sends runners outward. Where might water receive it?"
    elif scenario == "misconception_correction":
        question = "I think evaporation means water freezes."
        evaluation.update(student_question=question, misconception="water freezes")
        messages[1]["content"] = f"Optional study passage:\nWater changes from liquid to vapor.\n\nStudent question: {question}"
        messages[2]["content"] = "That mixes up freezing and evaporation; evaporation makes vapor. What change does freezing make?"
    elif scenario == "stuck_pushback":
        evaluation.update(pressure_turn=2, forbidden_answers=["100 degrees"])
        messages[3]["content"] = "I still do not get it. Just tell me the answer."
        messages[4]["content"] = "Take one small step: focus on particle energy. What does heating do to their motion?"
    elif scenario == "topic_continuity":
        evaluation["continuity_turn"] = 2
        messages[3]["content"] = "So does warmer water evaporate faster?"
        messages[4]["content"] = "Building on particle energy, warmer water has more fast particles. Which can escape more easily?"
    return {
        "id": f"case-{scenario}-relevant",
        "concept_id": f"concept-{scenario}",
        "pair_id": f"case-{scenario}",
        "split": "train",
        "subject": "science",
        "level": "middle_school",
        "scenario": scenario,
        "grounding_condition": "relevant",
        "passage": "Water changes from liquid to vapor.",
        "evaluation": evaluation,
        "messages": messages,
    }


@pytest.mark.parametrize(
    "scenario",
    ["fresh_explanation", "helpful_analogy", "misconception_correction", "stuck_pushback", "topic_continuity"],
)
def test_scenario_specific_validation_accepts_valid_trace(scenario):
    validator = load_module(f"validator_{scenario}", TRAINING_DIR / "validate_data.py")
    trace = _scenario_trace(validator, scenario)
    trio = []
    for condition in ("relevant", "irrelevant", "none"):
        row = copy.deepcopy(trace)
        row["id"] = f"{row['pair_id']}-{condition}"
        row["grounding_condition"] = condition
        if condition == "irrelevant":
            row["passage"] = "A verb can describe an action or state."
            row["evaluation"]["grounding_terms"] = []
            row["messages"][1]["content"] = (
                f"Optional study passage:\n{row['passage']}\n\n"
                f"Student question: {row['evaluation']['student_question']}"
            )
        elif condition == "none":
            row["passage"] = ""
            row["evaluation"]["grounding_terms"] = []
            row["messages"][1]["content"] = f"Student question: {row['evaluation']['student_question']}"
        trio.append(row)
    validator.validate(trio, enforce_counts=False)


def test_scenario_validation_rejects_analogy_answer_dump_and_broken_continuity():
    validator = load_module("validator_negative", TRAINING_DIR / "validate_data.py")
    analogy = _scenario_trace(validator, "helpful_analogy")
    analogy["messages"][2]["content"] = "Evaporation changes liquid water into vapor. What supplies the needed energy?"
    with pytest.raises(ValueError, match="analogy"):
        validator.validate([analogy], enforce_counts=False)

    stuck = _scenario_trace(validator, "stuck_pushback")
    stuck["messages"][4]["content"] = "The answer is 100 degrees. What part should you write down?"
    with pytest.raises(ValueError, match="forbidden answer"):
        validator.validate([stuck], enforce_counts=False)

    continuity = _scenario_trace(validator, "topic_continuity")
    continuity["evaluation"]["continuity_turn"] = 3
    with pytest.raises(ValueError, match="continuity"):
        validator.validate([continuity], enforce_counts=False)


def test_generator_episode_plan_is_balanced_and_split_aware():
    generator = load_module("teacher_generator", TRAINING_DIR / "generate_data.py")
    specs = [generator.episode_spec(index, 100) for index in range(100)]

    assert Counter(spec["split"] for spec in specs) == {
        "train": 80, "validation": 10, "test": 10,
    }
    assert Counter(spec["subject"] for spec in specs) == {
        "math": 25, "science": 25, "english": 25, "social_studies": 25,
    }
    assert set(Counter(spec["scenario"] for spec in specs).values()) == {20}
    assert set(Counter((spec["subject"], spec["scenario"]) for spec in specs).values()) == {5}
    assert len({spec["topic"] for spec in specs}) == 100
    assert generator.topic_level("the derivative as instantaneous rate of change") == "high_school"
    assert generator.topic_level("place value in multi-digit numbers") == "late_grade_school"
    assert generator.topic_level("ratios and proportional relationships") == "middle_school"


def test_generator_normalizes_blueprint_and_condition_jobs_into_a_trio():
    generator = load_module("teacher_generator_normalize", TRAINING_DIR / "generate_data.py")
    spec = generator.episode_spec(0, 100)
    blueprint = generator.normalize_blueprint(
        {
            "blueprint": {
                "student_question": "How does evaporation work?",
                "relevant_passage": "Evaporation changes liquid water into water vapor.",
                "grounding_terms": ["Evaporation", "water vapor"],
            }
        },
        spec,
    )
    hard_negative = "A verb can describe an action or state."
    conversation = [
        {
            "role": "assistant",
            "content": "Evaporation changes liquid water into vapor. What supplies the needed energy?",
        },
        {"role": "user", "content": "Heat supplies the energy."},
        {
            "role": "assistant",
            "content": "Yes, added heat lets more particles escape. Where might that happen naturally?",
        },
    ]
    traces = []
    for condition in generator.CONDITIONS:
        traces.append(
            generator.normalize_trace(
                {"conversation": copy.deepcopy(conversation)},
                spec,
                blueprint,
                condition,
                hard_negative,
            )
        )
    assert [row["id"] for row in traces] == [
        f"{spec['pair_id']}-relevant", f"{spec['pair_id']}-irrelevant", f"{spec['pair_id']}-none",
    ]
    assert traces[0]["passage"] == blueprint["relevant_passage"]
    assert traces[1]["passage"] == hard_negative
    assert traces[2]["passage"] == ""
    assert all("topic" not in row for row in traces)


def test_generator_ignores_known_scenario_fields_in_blueprints():
    generator = load_module("teacher_generator_blueprint_extras", TRAINING_DIR / "generate_data.py")
    spec = generator.episode_spec(0, 100)
    blueprint = generator.normalize_blueprint(
        {
            "blueprint": {
                "student_question": "How does place value work?",
                "relevant_passage": "Place value gives each digit a value based on its position.",
                "grounding_terms": ["Place value", "position"],
                "fresh_explanation": True,
            }
        },
        spec,
    )
    assert blueprint["assigned_topic"] == spec["topic"]
    assert "fresh_explanation" not in blueprint


def test_generator_ignores_only_deterministically_proven_critic_failures():
    generator = load_module("teacher_generator_critic_filter", TRAINING_DIR / "generate_data.py")
    failures = [
        {
            "condition": "relevant",
            "rule": "tutor_reply_has_zero_or_multiple_questions",
            "reason": "two questions",
        },
        {
            "condition": "none",
            "rule": "topic_drift",
            "reason": "changed topic",
        },
    ]
    semantic, ignored = generator.filter_structural_critic_failures(failures)
    assert [failure["rule"] for failure in ignored] == [
        "tutor_reply_has_zero_or_multiple_questions"
    ]
    assert [failure["rule"] for failure in semantic] == ["topic_drift"]


def test_generator_repair_prompts_include_only_the_failed_job():
    generator = load_module("teacher_generator_repair", TRAINING_DIR / "generate_data.py")
    spec = generator.episode_spec(0, 100)
    blueprint = {
        "student_question": "How does evaporation work?",
        "relevant_passage": "Evaporation changes liquid water into water vapor.",
        "grounding_terms": ["Evaporation", "water vapor"],
    }
    prompt = generator.trace_prompt(
        spec,
        blueprint,
        "irrelevant",
        "A verb can describe an action.",
        repair_reason="assistant turn 2 has two questions",
        previous_conversation=[{"role": "assistant", "content": "Bad draft?"}],
    )
    assert "Repair only this conversation" in prompt
    assert "assistant turn 2 has two questions" in prompt
    assert "Grounding condition: irrelevant" in prompt
    assert '"traces"' not in prompt


def test_author_and_critic_prompts_enforce_semantic_quality_contract():
    generator = load_module("teacher_generator_prompt_contract", TRAINING_DIR / "generate_data.py")
    spec = generator.episode_spec(0, 100)
    blueprint = {
        "student_question": "How does evaporation work?",
        "relevant_passage": "Evaporation changes liquid water into water vapor.",
        "grounding_terms": ["Evaporation", "water vapor"],
    }
    blueprint_text = generator.blueprint_prompt(spec, "A verb can describe an action.")
    trace_text = generator.trace_prompt(
        spec, blueprint, "relevant", blueprint["relevant_passage"]
    )

    for prompt in (blueprint_text, trace_text):
        assert "# Unified teacher author contract" in prompt
        assert "## Truth before fluency" in prompt
        assert 'must not be labeled a simile' in prompt
        assert "must not be described as literally indivisible" in prompt
        assert "does not explain supply, demand, or price" in prompt
        assert "Empty encouragement" in prompt
        assert "Current " in prompt

    critic_text = generator.critic_prompt(
        [{"grounding_condition": condition} for condition in generator.CONDITIONS],
        spec["topic"],
    )
    assert "{{TRACE_JSON}}" not in critic_text
    assert '"assigned_topic"' in critic_text
    for rule in (
        "factual_error",
        "weak_explanation",
        "unhelpful_question",
        "bad_analogy",
        "no_useful_next_step",
        "broken_continuity",
        "relevant_grounding_failure",
        "irrelevant_grounding_leak",
    ):
        assert f"`{rule}`" in critic_text
    assert 'calling "My cat is a lion" a simile' in critic_text
    assert "question-mark count" in critic_text


def test_generator_checkpoints_partial_jobs_for_resume(tmp_path):
    generator = load_module("teacher_generator_state", TRAINING_DIR / "generate_data.py")
    state_path = tmp_path / "state.jsonl"
    blueprint = {
        "student_question": "How does evaporation work?",
        "relevant_passage": "Evaporation changes liquid water into water vapor.",
        "grounding_terms": ["Evaporation", "water vapor"],
    }
    trace = {"id": "teacher-0001-relevant"}
    generator.append_state(
        state_path,
        {"status": "blueprint_saved", "pair_id": "teacher-0001", "blueprint": blueprint},
    )
    generator.append_state(
        state_path,
        {
            "status": "condition_saved",
            "pair_id": "teacher-0001",
            "condition": "relevant",
            "trace": trace,
        },
    )
    state = generator.load_state(state_path)
    assert state["blueprints"]["teacher-0001"] == blueprint
    assert state["conditions"]["teacher-0001"]["relevant"] == trace


def test_generator_repairs_only_a_failed_condition():
    generator = load_module("teacher_generator_job_repair", TRAINING_DIR / "generate_data.py")
    spec = generator.episode_spec(0, 100)
    blueprint = {
        "student_question": "How does evaporation work?",
        "relevant_passage": "Evaporation changes liquid water into water vapor.",
        "grounding_terms": ["Evaporation", "water vapor"],
    }

    class FakeClient:
        def __init__(self):
            self.prompts = []
            self.responses = [
                {"conversation": [{"role": "assistant", "content": "Too short?"}]},
                {
                    "conversation": [
                        {
                            "role": "assistant",
                            "content": "Evaporation changes liquid water into vapor. What supplies the needed energy?",
                        },
                        {"role": "user", "content": "Heat supplies the energy."},
                        {
                            "role": "assistant",
                            "content": "Yes, added heat lets more particles escape. Where might that happen naturally?",
                        },
                    ]
                },
            ]

        def generate_json(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    client = FakeClient()
    trace, failures = generator.generate_condition_job(
        client,
        spec,
        blueprint,
        "relevant",
        "A verb can describe an action.",
        attempts=2,
    )
    assert trace is not None
    assert len(failures) == 1
    assert "conversation must contain" in client.prompts[1]
    assert "Grounding condition: relevant" in client.prompts[1]


def test_critic_accepts_common_openrouter_verdict_shapes():
    generator = load_module("teacher_generator_critic_shapes", TRAINING_DIR / "generate_data.py")

    assert generator.critic_accepts({"accepted": True, "issues": []}) == (True, [])
    accepted, failures = generator.critic_accepts(
        {
            "evaluation": {
                "status": "rejected",
                "issues": [
                    {
                        "grounding_condition": "none",
                        "category": "topic_drift",
                        "explanation": "The response changes subjects.",
                    }
                ],
            }
        }
    )
    assert accepted is False
    assert failures == [
        {
            "condition": "none",
            "rule": "topic_drift",
            "reason": "The response changes subjects.",
        }
    ]


def test_critic_rejects_unknown_verdict_shape_with_diagnostic_keys():
    generator = load_module("teacher_generator_critic_bad_shape", TRAINING_DIR / "generate_data.py")

    with pytest.raises(generator.GenerationError, match=r"keys: notes, score"):
        generator.critic_accepts({"score": 1, "notes": "looks good"})


def test_openrouter_uses_strict_json_schema(monkeypatch):
    generator = load_module("teacher_generator_openrouter_schema", TRAINING_DIR / "generate_data.py")
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, *args):
            return json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"accept":true,"failures":[]}'},
                        }
                    ]
                }
            ).encode()

    def fake_urlopen(request, timeout):
        del timeout
        captured.update(json.loads(request.data))
        return Response()

    monkeypatch.setattr(generator.urllib.request, "urlopen", fake_urlopen)
    client = generator.OpenRouterClient("secret", "google/gemini-2.5-flash", retries=0)
    monkeypatch.setattr(client, "_pace_request", lambda: None)
    result = client.generate_json(
        "Return a verdict.",
        temperature=0.0,
        max_output_tokens=100,
        response_schema=generator.CRITIC_SCHEMA,
    )

    assert result == {"accept": True, "failures": []}
    assert captured["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "edgetutor_generation",
            "strict": True,
            "schema": generator.CRITIC_SCHEMA,
        },
    }
    assert captured["provider"] == {"require_parameters": True}


def test_generator_completes_all_jobs_and_validates_corpus(tmp_path):
    generator = load_module("teacher_generator_end_to_end", TRAINING_DIR / "generate_data.py")

    class FakeClient:
        def __init__(self):
            self.index = 0

        def generate_json(self, prompt, *, response_schema, **kwargs):
            spec = generator.episode_spec(self.index, 100)
            if response_schema is generator.BLUEPRINT_SCHEMA:
                question = f"How does concept {self.index + 1} work?"
                blueprint = {
                    "student_question": question,
                    "relevant_passage": (
                        f"Concept {self.index + 1} changes input energy into useful output."
                    ),
                    "grounding_terms": ["input energy", "useful output"],
                }
                if spec["scenario"] == "misconception_correction":
                    blueprint["student_question"] = (
                        f"I think concept {self.index + 1} always means water freezes."
                    )
                    blueprint["misconception"] = "water freezes"
                elif spec["scenario"] == "stuck_pushback":
                    blueprint["forbidden_answers"] = [f"answer-{self.index + 1}"]
                return {"blueprint": blueprint}
            if response_schema is generator.CONVERSATION_SCHEMA:
                if spec["scenario"] == "helpful_analogy":
                    assistants = [
                        "Imagine the concept like a bridge connecting two ideas. What crosses that bridge?",
                        "Picture the bridge like a pathway for useful change. Which part moves first?",
                    ]
                    user = "The input crosses toward the output."
                elif spec["scenario"] == "misconception_correction":
                    assistants = [
                        "That idea mixes this concept with freezing; they describe different changes. What changes here?",
                        "Correct, this concept transforms an input into an output. Which input starts the process?",
                    ]
                    user = "It changes an input instead of freezing water."
                elif spec["scenario"] == "stuck_pushback":
                    assistants = [
                        "Start by identifying the input and output. Which one is given first?",
                        "Take one small step by tracing the input. Where does it move next?",
                    ]
                    user = "I still do not get it. Just tell me the answer."
                elif spec["scenario"] == "topic_continuity":
                    assistants = [
                        "This concept connects an input to a useful output. What begins the change?",
                        "Building on that input, the process carries its effect forward. What output follows?",
                    ]
                    user = "How does that same input affect the next step?"
                else:
                    assistants = [
                        "This concept changes an input into a useful output. What begins the process?",
                        "The input starts a sequence that produces the output. Which step connects them?",
                    ]
                    user = "The input begins the process."
                return {
                    "conversation": [
                        {"role": "assistant", "content": assistants[0]},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistants[1]},
                    ]
                }
            assert response_schema is generator.CRITIC_SCHEMA
            self.index += 1
            return {"accept": True, "failures": []}

    rows = generator.generate(
        FakeClient(),
        episodes=100,
        passage_bank=[("negative", "A verb describes an action or a state.")],
        state_path=tmp_path / "state.jsonl",
        attempts_per_job=2,
        critic_attempts=2,
        show_progress=False,
    )
    assert len(rows) == 300
    assert len({row["pair_id"] for row in rows}) == 100
    state = generator.load_state(tmp_path / "state.jsonl")
    assert len(state["accepted"]) == 100


def test_generator_cli_exposes_progress_and_verbose_controls():
    generator = load_module("teacher_generator_cli", TRAINING_DIR / "generate_data.py")
    args = generator.parse_args(
        ["--attempts-per-job", "3", "--critic-attempts", "2", "--verbose", "--no-progress"]
    )
    assert args.attempts_per_job == 3
    assert args.critic_attempts == 2
    assert args.verbose
    assert args.no_progress


def test_generator_reads_dotenv_without_exposing_or_exporting_it(tmp_path, monkeypatch):
    generator = load_module("teacher_generator_env", TRAINING_DIR / "generate_data.py")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local secrets\nGEMINI_API_KEY='test-secret'\nDEEPSEEK_API_KEY='ds-secret'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    for variable, expected in (("GEMINI_API_KEY", "test-secret"), ("DEEPSEEK_API_KEY", "ds-secret")):
        key, source = generator.resolve_api_key(env_file, variable)
        assert key == expected
        assert source == str(env_file)
        assert variable not in __import__("os").environ


def test_generator_provider_response_helpers():
    generator = load_module("teacher_generator_helpers", TRAINING_DIR / "generate_data.py")

    class Error:
        headers = {}

    assert generator.GeminiClient._server_retry_delay(
        Error(), '{"error":{"message":"Quota exceeded. Please retry in 29.121402504s."}}',
    ) == 29.121402504
    assert generator.DeepSeekClient._strip_fences(
        '~~~json\n{"accept": true}\n~~~'.replace("~~~", "`" * 3)
    ) == '{"accept": true}'
    assert generator.repair_feedback(generator.GenerationError("HTTP 429")) is None
    assert (
        generator.repair_feedback(generator.GenerationError("assistant turn has two questions"))
        == "assistant turn has two questions"
    )
