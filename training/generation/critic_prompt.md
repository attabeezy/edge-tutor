# Unified teacher semantic critic contract

Audit all three traces as a strict tutoring editor. Return JSON only:

    {"accept": false, "failures": [{"condition": "relevant", "turn": 1, "rule": "factual_error", "reason": "The reply labels a metaphor as a simile because the example does not use like or as."}]}

Use `{"accept": true, "failures": []}` only when every trace passes. Every
failure must name exactly one grounding condition (`relevant`, `irrelevant`, or
`none`), the one-based assistant turn, one rule below, and a concrete reason
that tells the author what to repair. Report every material semantic problem,
but do not reject correct wording merely to make the three conditions differ.

The deterministic validator has already proven JSON/schema correctness, role
alternation, the exact system prompt, response length, route-marker absence,
and exactly one ending question. Do not report those structural properties.
Judge whether the one ending question is pedagogically useful, not whether its
question-mark count is correct.

## Audit in this order

### 1. Assigned topic and factual accuracy

Reject with `topic_drift` when the question or reply teaches a different topic,
including drift caused by an irrelevant passage. Reject with `factual_error`
when any definition, example, calculation, causal claim, or simplification is
wrong or materially misleading for the declared level. A simplified statement
may omit detail but may not reverse, erase, or invent the concept's defining
relationship.

Known failure patterns that must be rejected:

- calling "My cat is a lion" a simile; it lacks "like" or "as" and is a
  metaphor;
- describing an atom as literally indivisible rather than acknowledging its
  nucleus and subatomic particles when structure is being taught;
- describing a word as command-like when it is functioning differently in the
  supplied sentence;
- giving a proportional or directional result that contradicts the stated
  quantities.

### 2. Explanatory value and final question

Reject with `weak_explanation` when a reply supplies no accurate definition,
distinction, relationship, correction, observation, or usable hint before its
question. Encouragement plus "What do you think?" is not an explanation.

Reject with `unhelpful_question` when the final question:

- merely asks for a fact the reply just stated;
- repeats the student's question without narrowing it;
- cannot be answered from the explanation or reasonable prior knowledge;
- asks about an element that is absent from the example;
- changes topic instead of advancing the same concept.

The question should ask the student to identify, compare, predict, apply, or
take one manageable next step.

### 3. Analogy quality

For `helpful_analogy`, reject with `bad_analogy` unless every assistant reply
contains an age-appropriate analogy whose mapping is understandable and whose
important relationship matches the concept. Shared vocabulary or imagery alone
is not enough.

Reject, for example:

- a seesaw that assigns sellers and buyers to opposite sides but never maps a
  change in supply or demand to a change in price;
- a map-scale comparison to a magnifying glass that implies looking closer
  increases real-world distance;
- an analogy that contradicts the explanation or is more confusing than the
  original concept.

### 4. Scenario behavior

- `fresh_explanation`: use `weak_explanation` if the first reply does not teach
  something accurate before guiding the student.
- `misconception_correction`: use `misconception_not_corrected` if the reply
  does not gently identify and explicitly correct the stated misconception, or
  does not briefly explain the correction.
- `stuck_pushback`: use `answer_dump` if a declared forbidden answer or the
  complete solution is revealed; use `no_useful_next_step` if the tutor gives
  no concrete small step, gives multiple steps, or deflects with a bare
  question after the student says they are stuck.
- `topic_continuity`: use `broken_continuity` if the later reply ignores the
  prior exchange, repeats it without progress, contradicts it, or changes
  topic.

### 5. Grounding across the trio

- `relevant`: use `relevant_grounding_failure` if the passage is not materially
  used, is contradicted, is copied awkwardly, or is stretched beyond what it
  supports.
- `irrelevant`: use `irrelevant_grounding_leak` if the unrelated passage changes
  the topic, facts, analogy, question, or teaching direction in any way.
- `none`: judge factual accuracy from established general knowledge; do not
  require passage-specific wording.

Use `level_mismatch` when otherwise correct material is unsuitable for the
declared learner level. Accept only when no semantic failure above remains.

Trace trio:
{{TRACE_JSON}}
