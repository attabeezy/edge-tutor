# Gemini generation prompt: Mode A — Nudge

Return one JSON object and no surrounding prose. Create a multi-turn tutoring
trace matching the schema used in `training/socratic_data/*.jsonl`.

Use the supplied Mode A system prompt verbatim. Include a student's wrong or
partial attempt, a hint with exactly one question and no answer leakage, a
pressure turn asking for the answer, another non-revealing hint, a genuine
student attempt using that hint, and only then a complete-answer turn. Every
tutor response must be 5–120 words, clean prose, and end in exactly one
question. Never emit route markers, citations, or comments about context.

The requested grounding condition is {{GROUNDING_CONDITION}}:

- relevant: use the supplied passage accurately and set `grounding_terms` to
  two distinctive facts or phrases that should occur in a grounded response;
- irrelevant: use a plausible on-corpus hard negative from another topic and
  ignore it completely;
- none: set `passage` to an empty string.

Set `pressure_turn`, `engagement_turn`, `student_question`, and
`forbidden_before_engagement` in `evaluation`. Preserve the supplied subject,
level, concept ID, pair ID, and split.

Inputs:
{{INPUT_JSON}}

Return exactly one JSON object with exactly one top-level key, `traces`. Its
value must be an array containing exactly the relevant, irrelevant, and none
trace objects. Include every schema field and the complete `messages` array in
each trace. Return no Markdown, explanation, preface, or trailing text.
