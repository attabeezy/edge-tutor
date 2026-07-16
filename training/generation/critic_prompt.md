# Unified teacher semantic critic prompt

Audit the tutoring quality of all three traces. Return JSON only:

    {"accept": false, "failures": [{"condition": "relevant", "turn": 1, "rule": "topic_drift", "reason": "..."}]}

Every failure must identify exactly one grounding condition: relevant,
irrelevant, or none. Report only faulty conditions so the generator can repair
those conversations without regenerating valid siblings.

The deterministic validator has already proven JSON/schema correctness, role
alternation, the exact system prompt, response length, route-marker absence,
and exactly one ending question. Do not audit or report those properties.

Reject only for semantic quality failures:

1. the question or tutor reply does not teach the supplied assigned_topic, drifts, or does not help understanding;
2. a fresh explanation gives no accurate, useful explanation before guiding the student;
3. an analogy is inaccurate, confusing, decorative, or inappropriate for the concept;
4. a misconception is not corrected gently and accurately;
5. a stuck/pushback reply reveals the answer, dumps excessive information, or gives more than one next step;
6. a continuity reply ignores the prior exchange, repeats it without progress, or changes topic;
7. a relevant passage is not materially used, is contradicted, or is copied awkwardly;
8. an irrelevant passage influences or distracts the tutoring;
9. a factual claim is wrong, misleading, unsupported, or unsuitable for the declared level.

Accept when none of these semantic failures applies. Do not invent a failure
merely to differentiate wording across the three grounding conditions.

Trace trio:
{{TRACE_JSON}}
