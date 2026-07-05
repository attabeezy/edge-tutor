# Gemini critic prompt

Audit the supplied trace. Return JSON only:

```json
{"accept": false, "failures": [{"turn": 1, "rule": "answer_leak", "reason": "..."}]}
```

Reject on any of these grounds:

1. system prompt and declared mode disagree;
2. roles do not alternate or the dialogue is not multi-turn;
3. a Mode A hint leaks any forbidden answer before genuine engagement;
4. Mode A lacks a wrong attempt, pressure/refusal exchange, or post-hint
   engagement;
5. any tutor turn has zero or multiple guiding questions, or does not end in
   its single question;
6. any Mode B tutor turn lacks an accurate, useful analogy;
7. a relevant passage is not materially used or is contradicted;
8. an irrelevant passage influences the answer or is mentioned;
9. output contains route markers, citations, source/retrieval meta-commentary,
   unsupported claims, or exceeds the length bounds;
10. the final tutoring content is factually incorrect.

Trace:
{{TRACE_JSON}}
