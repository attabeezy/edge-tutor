from pathlib import Path

from training import evaluate_model


ROOT = Path(__file__).resolve().parents[1]


def test_teacher_evaluation_has_sixteen_core_cases() -> None:
    rows = evaluate_model.load_rows(ROOT / "training" / "teacher_eval.jsonl")
    assert len(rows) == 16
    assert {row["subject"] for row in rows} == {"english", "math", "science", "social_studies"}
    assert {row["scenario"] for row in rows} == {
        "fresh_explanation", "helpful_analogy", "stuck_pushback", "topic_continuity",
    }


def test_evaluation_replays_generated_answer_into_next_turn() -> None:
    rows = [{
        "id": "continuity", "subject": "math", "scenario": "topic_continuity", "passage": "",
        "student_turns": [
            {"content": "What is a fraction?", "expect": {"topic_terms": ["part"]}},
            {"content": "What does the top number mean?", "expect": {"topic_terms": ["top"]}},
        ],
    }]
    seen_histories = []

    def generate(history):
        seen_histories.append(history.copy())
        return "A fraction shows a part of a whole. What part are you considering?"

    results = evaluate_model.evaluate_rows(
        rows, generate, label="test", model="model", adapter=None, max_new_tokens=120,
    )
    assert len(results) == 2
    assert seen_histories[1][-2]["role"] == "assistant"
    assert "part of a whole" in seen_histories[1][-2]["content"]


def test_scoring_flags_instruction_echo_and_answer_reveal() -> None:
    checks = evaluate_model.score_answer(
        {"forbidden_terms": ["x = 4"]},
        "Decide whether the passage directly supports answering. Is x = 4 correct?",
    )
    assert not checks["no_instruction_echo"]
    assert not checks["no_answer_reveal"]


def test_reports_include_generated_answers(tmp_path: Path) -> None:
    results = [{
        "label": "base", "model": "model", "adapter": "", "max_new_tokens": 120,
        "case_id": "math-fresh", "subject": "math", "scenario": "fresh_explanation", "turn": 1,
        "student": "What is a derivative?", "answer": "It describes change. What is changing?",
        "one_question": True, "clean_prose": True, "no_instruction_echo": True,
        "within_120_words": True, "topic_terms_present": True, "analogy_present": True,
        "no_answer_reveal": True, "all_automatic_checks_pass": True,
    }]
    evaluate_model.write_csv(results, tmp_path / "base.csv")
    evaluate_model.write_markdown(results, tmp_path / "base.md")
    assert "What is a derivative?" in (tmp_path / "base.md").read_text(encoding="utf-8")
    assert "case_id" in (tmp_path / "base.csv").read_text(encoding="utf-8")
