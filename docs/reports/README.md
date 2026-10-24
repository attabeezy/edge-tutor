# Validation evidence

This directory contains durable device and host-side evidence used for runtime,
retrieval, and answer-quality decisions.

## Keep

- Raw CSV reports, because they preserve prompts, answers, timing, memory, and
  source data for later analysis.
- Generated Markdown reports when they make a raw run easy to review.
- A scored assessment for each release-candidate validation run.

## Do not add

- ADB screenshots used only to verify that an activity launched.
- Intermediate UI redesign captures.
- Empty or partial device-command output.

Those local artifacts are covered by repository ignore rules. A screenshot
should be committed only when it is deliberately renamed and referenced as
durable product or validation evidence.

The current scored assessment is
[`baseline-assessment.md`](../../papers/asoc-paper/data/device/baseline-assessment.md).
Raw device and retrieval bundles retained for the paper are under
`docs/papers/asoc-paper/data/`.

Older reports describe the model and prompt contract used during that run. In
particular, marker-routing reports remain valid historical evidence even though
the planned Socratic model removes markers. Do not rewrite old assessments to
match current plans.
