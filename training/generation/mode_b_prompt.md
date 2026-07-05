# Gemini generation prompt: Mode B — Socratic Explain

Return one JSON object and no surrounding prose. Create a multi-turn tutoring
trace matching the schema used in `training/socratic_data/*.jsonl`.

Use the supplied Mode B system prompt verbatim. Every tutor turn must explain
correct content through an explicit analogy and end in exactly one guiding
question. Continue from the student's response rather than restarting. Keep
each tutor response between 5 and 120 words. Never emit route markers,
citations, answers framed as a dump, or comments about context.

The requested grounding condition is {{GROUNDING_CONDITION}}. For `relevant`,
use the passage and provide two distinctive `grounding_terms`. For
`irrelevant`, use a real hard-negative chunk from another corpus topic and
ignore it silently. For `none`, use an empty passage.

Inputs:
{{INPUT_JSON}}

Return exactly one JSON object with exactly one top-level key, `traces`. Its
value must be an array containing exactly the relevant, irrelevant, and none
trace objects. Include every schema field and the complete `messages` array in
each trace. Return no Markdown, explanation, preface, or trailing text.
