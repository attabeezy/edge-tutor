# Unified teacher trace generation

teacher_prompt.md defines the single authoring behavior and is injected into
every blueprint and dialogue job. Every returned trio is independently audited
with critic_prompt.md; only accepted trios are retained. The three records
share a pair_id, question, scenario, and teacher_v1 system prompt while changing
the passage condition.

topic_plan.json assigns five distinct concepts to every subject/scenario cell.
The model writes a question and passage for that assigned concept instead of
choosing its own topic, preventing near-duplicate clusters.

The checked-in training/teacher_data JSONL is the training source of truth.
Model output remains untrusted and must pass:

    python training/validate_data.py

The validator checks structure, balancing, scenario metadata, and detectable
style invariants. The critic and human spot review establish semantic
correctness, actual relevance, useful analogies, and continuity.

training/generate_data.py first creates a compact episode blueprint, then
generates and validates relevant, irrelevant, and no-passage conversations as
separate resumable jobs. A failed condition is repaired with its exact
validation or critic feedback without regenerating valid siblings. The critic
runs only after the trio is complete.

Blueprints and individual conditions are checkpointed immediately. A tqdm bar
shows completed jobs, accepted episodes, retries, and unresolved episodes.
Expected repair attempts stay quiet; pass --verbose for detailed JSON events or
--no-progress for machine-oriented log collection.

The semantic critic does not re-audit question count, word count, schema, roles,
or the system prompt because the deterministic validator has already proven
those invariants.

For the first teacher corpus, pass the retained Socratic corpus as the passage bank:

    python training/generate_data.py --passage-bank training/socratic_data --replace

Afterward, the existing teacher corpus is the default passage bank for future
replacement runs.
