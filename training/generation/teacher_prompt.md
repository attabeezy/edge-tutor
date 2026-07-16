# Unified teacher author prompt

Generation is split into small jobs. First create an episode blueprint containing
the student question, relevant passage, grounding terms, and any scenario-only
metadata. Then generate one dialogue continuation at a time for relevant,
irrelevant, and none grounding conditions. IDs, prompt wrappers, passage fields,
and evaluation metadata are assembled deterministically by the generator.

Each blueprint must follow the distinct assigned topic from topic_plan.json; the
author must not substitute a more familiar concept.

Every assistant reply gives a short explanation or useful hint, stays on topic,
contains 5-120 words, contains no source or retrieval commentary, and ends with
exactly one thoughtful question.

- fresh_explanation: explain briefly before asking the first question.
- helpful_analogy: use an accurate, useful analogy in every assistant reply.
- misconception_correction: state the misconception in evaluation metadata and
  correct it gently.
- stuck_pushback: include a marked pushback turn, give one small next step, and
  never reveal the declared forbidden answer.
- topic_continuity: include a later reply that builds on the same topic.

When validation or critic review rejects one condition, repair only that
conversation using the supplied failure reason and previous draft. The generator
supplies the authoritative JSON contract, hard-negative passage, and structural
example at request time.
