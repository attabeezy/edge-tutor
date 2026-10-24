# EdgeTutor unified teacher fine-tuning

The `edge_tutor.training` package contains the unified teacher-data pipeline,
the 16-conversation held-out evaluator, and the Qwen3.5-0.8B Colab workflow.
Training data lives in `data/teacher/`; author and critic prompts live in
`data/prompts/`.

## Dataset contract

- data/teacher/train.jsonl: 240 traces
- data/teacher/validation.jsonl: 30 traces
- data/teacher/test.jsonl: 30 traces
- 100 episodes across four subjects and five scenarios
- five episodes, or 15 passage-conditioned records, in each subject/scenario cell
- 100 minimal trios containing relevant, irrelevant hard-negative, and no-passage variants
- 100 preassigned, unique concepts from data/prompts/topic_plan.json

All traces use the exact teacher_v1 system prompt. Every tutor reply gives a
short explanation or useful hint, stays on topic, contains 5-120 words, and
ends with exactly one thoughtful question. Analogies are required on every turn
only in helpful_analogy episodes.

Validate from the repository root:

    uv run python -m edge_tutor.training.validate_data

The package is installed by `uv sync`; otherwise set `PYTHONPATH=src`.

## Generate a replacement

The generator uses DeepSeek by default and supports Gemini and OpenRouter. It
resolves the provider key from the process environment, the ignored root .env,
or a hidden interactive prompt; it never accepts or stores a key in command
arguments.

The generator creates a small episode blueprint, generates each passage
condition as a separate job, then critic-checks the completed trio. It repairs
only failed conditions, continues past unresolved episodes, and checkpoints
blueprints plus individual valid conditions in
data/teacher/.generate_teacher_data.v2.state.jsonl. Rerunning resumes those jobs.

The v2 checkpoint is intentionally separate from earlier runs because the fixed
100-topic plan replaces model-chosen topics and prevents near-duplicate episodes.

A tqdm progress bar is shown by default. Use --verbose for detailed JSON retry
events or --no-progress for log collectors. The final corpus is validated and
the three split files are replaced atomically only when all episodes pass.
Future runs can use data/teacher itself as the default passage bank.

DeepSeek and OpenRouter use a 0.5-second request interval and cap output at 8192
tokens. Gemini uses a 3.2-second interval and honors server-directed quota
delays. Use --provider and --model to change the active backend.

## Human qualification and cutover

Before training, review one complete trio from every subject/scenario cell: 20
episodes and 60 records. Check factual accuracy, scenario behavior, topic
continuity, and relevant/irrelevant/none grounding behavior.

    uv run python -m edge_tutor.training.validate_data --review-sample docs/reports/teacher-data/teacher-data-review.jsonl

## Train and evaluate

Open `src/edge_tutor/training/train_model.ipynb` in a GPU Colab runtime. It
validates `data/teacher`, downloads Qwen/Qwen3.5-0.8B, trains one epoch with
rank 8 / alpha 16 QLoRA, evaluates base, adapter, and merged models on
teacher_eval.jsonl, then exports a 4-bit HQQ MNN model.

The 16 evaluator conversations remain excluded from training data. Run them
locally with:

    uv run --extra training python -m edge_tutor.training.evaluate_model `
      --label adapter `
      --model Qwen/Qwen3.5-0.8B `
      --adapter local/models/qwen35-tutor-v1/adapter `
      --output-dir docs/reports/teacher-eval

Omit --adapter for the base model and point --model at merged weights for the
merged model. The evaluator writes a CSV and Markdown transcript; automatic
checks are guardrails and the answers still require human review.
