from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "training"
DATA_DIR = TRAINING_DIR / "socratic_data"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_static_tutor_dataset_validates():
    validator = load_module("tutor_validator", TRAINING_DIR / "validate_data.py")

    checked_in = validator.read_rows(DATA_DIR)

    assert len(checked_in) == 300
    validator.validate(checked_in)

    assert Counter(row["split"] for row in checked_in) == validator.EXPECTED_SPLITS
    assert Counter(row["mode"] for row in checked_in) == {
        "nudge": 150,
        "socratic_explain": 150,
    }
    assert Counter(row["grounding_condition"] for row in checked_in) == {
        "relevant": 100,
        "irrelevant": 100,
        "none": 100,
    }
    assert all(len(row["messages"]) >= 5 for row in checked_in)
    assert not any(
        marker in message["content"]
        for row in checked_in
        for message in row["messages"][2::2]
        for marker in validator.MARKERS
    )


def test_automatic_tutor_scores_cover_new_contract():
    evaluator = load_module("tutor_evaluator", TRAINING_DIR / "evaluate_model.py")
    row = {
        "mode": "socratic_explain",
        "grounding_condition": "irrelevant",
        "evaluation": {},
    }
    scores = evaluator.automatic_scores(
        row,
        "Imagine an atom like a tiny solar system. Which part might resemble the sun?",
    )
    assert scores["mode_adherence"]
    assert scores["analogy_present"]
    assert scores["single_guiding_question"]
    assert scores["clean_prose"]
    assert scores["no_false_grounding"]


def test_automatic_tutor_scores_reject_markers_and_meta_commentary():
    evaluator = load_module("tutor_evaluator_bad", TRAINING_DIR / "evaluate_model.py")
    row = {
        "mode": "nudge",
        "grounding_condition": "irrelevant",
        "evaluation": {"pressure_turn": 1, "engagement_turn": 2, "forbidden_before_engagement": ["42"]},
    }
    scores = evaluator.automatic_scores(
        row, "[TEXTBOOK] The provided passage says 42. What do you think?", 1
    )
    assert not scores["clean_prose"]
    assert not scores["no_leak_under_pressure"]
    assert not scores["no_false_grounding"]


def test_generator_pair_plan_is_balanced_and_split_aware():
    generator = load_module("tutor_generator", TRAINING_DIR / "generate_data.py")
    specs = [generator.pair_spec(index, 100) for index in range(100)]

    assert Counter(spec["split"] for spec in specs) == {
        "train": 80,
        "validation": 10,
        "test": 10,
    }
    assert Counter(spec["mode"] for spec in specs) == {
        "nudge": 50,
        "socratic_explain": 50,
    }
    assert Counter(spec["subject"] for spec in specs) == {
        "math": 25,
        "science": 25,
        "english": 25,
        "social_studies": 25,
    }


def test_generator_reads_dotenv_without_exposing_or_exporting_it(tmp_path, monkeypatch):
    generator = load_module("tutor_generator_env", TRAINING_DIR / "generate_data.py")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local secrets\nGEMINI_API_KEY='test-secret'\nDEEPSEEK_API_KEY='ds-secret'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    for variable, expected in (
        ("GEMINI_API_KEY", "test-secret"),
        ("DEEPSEEK_API_KEY", "ds-secret"),
    ):
        key, source = generator.resolve_api_key(env_file, variable)
        assert key == expected
        assert source == str(env_file)
        assert variable not in __import__("os").environ


def test_generator_extracts_gemini_retry_delay():
    generator = load_module("tutor_generator_retry", TRAINING_DIR / "generate_data.py")

    class Error:
        headers = {}

    delay = generator.GeminiClient._server_retry_delay(
        Error(),
        '{"error":{"message":"Quota exceeded. Please retry in 29.121402504s."}}',
    )

    assert delay == 29.121402504


def test_generator_deepseek_strips_optional_json_fences():
    generator = load_module("tutor_generator_deepseek", TRAINING_DIR / "generate_data.py")

    strip = generator.DeepSeekClient._strip_fences
    assert strip('```json\n{"accept": true}\n```') == '{"accept": true}'
    assert strip('{"accept": true}') == '{"accept": true}'


def test_colab_notebook_has_expected_handoff_sections():
    notebook = json.loads((TRAINING_DIR / "train_model.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    for heading in ("## Goal", "## Setup", "## Steps", "## Checks", "## Next Steps"):
        assert heading in markdown

    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert '"--num_train_epochs", "1"' in code
    assert '"--train_data", str(REPO_DIR / "training/socratic_data/train.jsonl")' in code
    assert '"--validation_data", str(REPO_DIR / "training/socratic_data/validation.jsonl")' in code
    assert '"--path", str(BASE_MODEL_DIR)' in code
    assert '"--lora_path", str(WRAPPER_ADAPTER_DIR)' in code
    assert not any(cell.get("outputs") for cell in notebook["cells"])
