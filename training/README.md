# EdgeTutor unified teacher fine-tuning

This directory contains the unified teacher-data pipeline, the 16-conversation
held-out evaluator, and the Qwen3.5-0.8B Colab workflow.

## Dataset contract

- teacher_data/train.jsonl: 240 traces
- teacher_data/validation.jsonl: 30 traces
- teacher_data/test.jsonl: 30 traces
- 100 episodes across four subjects and five scenarios
- five episodes, or 15 passage-conditioned records, in each subject/scenario cell
- 100 minimal trios containing relevant, irrelevant hard-negative, and no-passage variants
- 100 preassigned, unique concepts from generation/topic_plan.json

All traces use the exact teacher_v1 system prompt. Every tutor reply gives a
short explanation or useful hint, stays on topic, contains 5-120 words, and
ends with exactly one thoughtful question. Analogies are required on every turn
only in helpful_analogy episodes.

Validate from the repository root:

    python training/validate_data.py

## Generate a replacement

The generator uses DeepSeek by default and supports Gemini and OpenRouter. It
resolves the provider key from the process environment, the ignored root .env,
or a hidden interactive prompt; it never accepts or stores a key in command
arguments.

For the first teacher corpus, use the retained Socratic data as the passage bank:

    python training/generate_data.py --passage-bank training/socratic_data --replace

The generator creates a small episode blueprint, generates each passage
condition as a separate job, then critic-checks the completed trio. It repairs
only failed conditions, continues past unresolved episodes, and checkpoints
blueprints plus individual valid conditions in
training/.generate_teacher_data.v2.state.jsonl. Rerunning resumes those jobs.

The v2 checkpoint is intentionally separate from earlier runs because the fixed
100-topic plan replaces model-chosen topics and prevents near-duplicate episodes.

A tqdm progress bar is shown by default. Use --verbose for detailed JSON retry
events or --no-progress for log collectors. The final corpus is validated and
the three split files are replaced atomically only when all episodes pass.
Future runs can use teacher_data itself as the default passage bank.

DeepSeek and OpenRouter use a 0.5-second request interval and cap output at 8192
tokens. Gemini uses a 3.2-second interval and honors server-directed quota
delays. Use --provider and --model to change the active backend.

## Human qualification and cutover

Before training, review one complete trio from every subject/scenario cell: 20
episodes and 60 records. Check factual accuracy, scenario behavior, topic
continuity, and relevant/irrelevant/none grounding behavior.

    python training/validate_data.py --review-sample reports/teacher-data-review.jsonl

Keep socratic_data, mode_a_prompt.md, mode_b_prompt.md, and
migrate_legacy_dataset.py until the teacher corpus has passed structural
validation, critic filtering, the 20-cell human review, and the held-out model
comparison. Remove them together in the later cutover commit.

## Train and evaluate

Open train_model.ipynb in a GPU Colab runtime. It validates teacher_data,
downloads Qwen/Qwen3.5-0.8B, trains one epoch with rank 8 / alpha 16 QLoRA,
evaluates base, adapter, and merged models on teacher_eval.jsonl, then exports a
4-bit HQQ MNN model.

The 16 evaluator conversations remain excluded from training data. Run them
locally with:

    python training/evaluate_model.py `
      --label adapter `
      --model Qwen/Qwen3.5-0.8B `
      --adapter local/models/qwen35-tutor-v1/adapter `
      --output-dir reports/teacher-eval

Omit --adapter for the base model and point --model at merged weights for the
merged model. The evaluator writes a CSV and Markdown transcript; automatic
checks are guardrails and the answers still require human review.
