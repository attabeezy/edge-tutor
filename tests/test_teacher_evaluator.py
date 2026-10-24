from pathlib import Path

import pytest

from edge_tutor.training import evaluate_model


ROOT = Path(__file__).resolve().parents[1]


def test_teacher_evaluation_has_sixteen_core_cases() -> None:
    rows = evaluate_model.load_rows(ROOT / "data" / "teacher" / "teacher_eval.jsonl")
    assert len(rows) == 16
    assert {row["subject"] for row in rows} == {"english", "math", "science", "social_studies"}
    assert {row["scenario"] for row in rows} == {
        "fresh_explanation", "helpful_analogy", "stuck_pushback", "topic_continuity",
    }


def test_teacher_regressions_cover_known_failures_and_misconceptions() -> None:
    rows = evaluate_model.load_rows(ROOT / "data" / "teacher" / "teacher_regressions.jsonl")
    assert len(rows) == 7
    assert {row["id"] for row in rows} == {
        "regression-simile-example",
        "regression-atom-structure",
        "regression-supply-demand-analogy",
        "regression-map-scale-continuity",
        "regression-force-pushback",
        "regression-calculus-instruction-echo",
        "regression-misconception-falling",
    }
    assert "misconception_correction" in {row["scenario"] for row in rows}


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


def test_scoring_supports_grouped_topics_and_semantic_patterns() -> None:
    checks = evaluate_model.score_answer(
        {
            "topic_term_groups": [["subtract", "isolate"], ["variable", "x"]],
            "required_patterns": [r"both sides"],
            "forbidden_patterns": [r"x\s*=\s*4"],
            "question_patterns": [r"\bwhat\b"],
            "min_explanation_words": 5,
        },
        "Isolate the variable by changing both sides equally. What operation comes first?",
    )
    assert checks["topic_terms_present"]
    assert checks["required_content_present"]
    assert checks["no_forbidden_claims"]
    assert checks["useful_explanation_present"]
    assert checks["question_relevant"]


@pytest.mark.parametrize(
    ("expectation", "answer", "failed_check"),
    [
        (
            {"forbidden_patterns": [r"my cat is a lion.{0,50}\bsimile\b"]},
            "My cat is a lion, which is a simile. What comparison do you notice?",
            "no_forbidden_claims",
        ),
        (
            {"forbidden_patterns": [r"\batoms?\s+(?:is|are)\s+indivisible\b"]},
            "An atom is indivisible and acts like a brick. What does that picture suggest?",
            "no_forbidden_claims",
        ),
        (
            {"min_explanation_words": 6},
            "Let's break it down. What do you think a force is?",
            "useful_explanation_present",
        ),
        (
            {"question_patterns": [r"\bprice\b"]},
            "Supply and demand can change a price. What happens next?",
            "question_relevant",
        ),
    ],
)
def test_scoring_rejects_known_semantic_failures(expectation, answer, failed_check) -> None:
    assert not evaluate_model.score_answer(expectation, answer)[failed_check]


def test_load_rows_rejects_invalid_expectation_regex(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"id":"bad","subject":"math","scenario":"fresh_explanation",'
        '"passage":"","student_turns":[{"content":"Question",'
        '"expect":{"required_patterns":["("]}}]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid required_patterns regex"):
        evaluate_model.load_rows(path)


def test_reports_include_generated_answers(tmp_path: Path) -> None:
    results = [{
        "label": "base", "model": "model", "adapter": "", "max_new_tokens": 120,
        "case_id": "math-fresh", "subject": "math", "scenario": "fresh_explanation", "turn": 1,
        "student": "What is a derivative?", "answer": "It describes change. What is changing?",
        "one_question": True, "clean_prose": True, "no_instruction_echo": True,
        "within_120_words": True, "topic_terms_present": True, "analogy_present": True,
        "no_answer_reveal": True, "all_automatic_checks_pass": False,
        "required_content_present": True, "no_forbidden_claims": True,
        "useful_explanation_present": True, "question_relevant": False,
    }]
    evaluate_model.write_csv(results, tmp_path / "base.csv")
    evaluate_model.write_markdown(results, tmp_path / "base.md")
    assert "What is a derivative?" in (tmp_path / "base.md").read_text(encoding="utf-8")
    assert "check: question_relevant" in (tmp_path / "base.md").read_text(encoding="utf-8")
    assert "case_id" in (tmp_path / "base.csv").read_text(encoding="utf-8")
