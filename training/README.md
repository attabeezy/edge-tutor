# EdgeTutor Socratic fine-tuning

This directory contains the 300-trace, multi-turn Socratic tutoring dataset and
the Qwen3.5-0.8B Colab workflow.

## Dataset contract

- `socratic_data/train.jsonl`: 240 traces
- `socratic_data/validation.jsonl`: 30 traces
- `socratic_data/test.jsonl`: 30 held-out traces
- 150 Mode A (`nudge`) and 150 Mode B (`socratic_explain`) traces
- 100 minimal trios, each containing relevant, irrelevant hard-negative, and
  absent-passage variants

Mode A includes a wrong attempt, answer pressure, refusal, genuine engagement,
and a final explanation. Mode B uses an analogy and one guiding question on
each tutor turn. Tutor output contains no route markers or source commentary.

Validate from the repository root:

```powershell
python training/validate_data.py
```

`generation/` contains the two Gemini authoring prompts and independent critic
prompt. The current dataset is a deterministic bootstrap migration from the
previous 60-concept corpus. Expand or replace it only with critic-approved,
human-spot-checked traces; structural validation is not a substitute for
semantic review.

Generate a complete replacement (DeepSeek by default):

```powershell
# In the repository root .env:
# DEEPSEEK_API_KEY=your-key
python training/generate_data.py --replace
```

The generator first uses the provider's key variable (`DEEPSEEK_API_KEY`,
`GEMINI_API_KEY`, or `OPENROUTER_API_KEY`) from the process environment, then
checks the ignored root `.env`, and finally prompts without echoing the key.
Use `--env-file` only when a different dotenv path is needed. Never put a key
in a command-line argument or committed file. Progress is emitted as one JSON
event per line. The generator creates each relevant/irrelevant/absent trio,
sends it through a separate critic pass by the same provider, and checkpoints
accepted trios in `training/.generate_data.state.jsonl`, resumes after
interruption, runs the programmatic validator, and only then atomically
replaces the three JSONL files. It never stores the API key.

`--provider deepseek` (the default) uses `deepseek-chat` through the paid
DeepSeek API with a 0.5-second request interval and standard backoff on
HTTP 429. Author output is capped at DeepSeek's 8192-token limit; a truncated
trio is treated as a failed attempt and retried.

`--provider openrouter` sends the same `deepseek-chat` requests through
OpenRouter's OpenAI-compatible API using `OPENROUTER_API_KEY`, with the same
0.5-second interval, 8192-token cap, and retry behavior as `--provider
deepseek`. Use `--model` to route to a different OpenRouter-hosted model.

`--provider gemini` keeps the original path. Its default 3.2-second request
interval stays below a 20-request-per-minute free-tier limit, HTTP 429
responses use Gemini's requested retry delay, and if quota remains unavailable
after the server-directed wait, generation stops instead of repeating
minute-long retries. Accepted pairs remain in the checkpoint. Check the
project's active limits in AI Studio, then rerun after the relevant reset or
after enabling billing. Checkpoint pair IDs keep the historical `gemini-`
prefix regardless of provider, so runs resume across provider switches.

Use `--model` to select another model from the active provider, or
`--pairs 10` with a separate `--data-dir` and `--state` for a small pipeline
trial. Existing dataset files are not replaced unless `--replace` is explicit.

## Train and export

Open `train_model.ipynb` in a GPU Colab runtime. It validates the data,
downloads `Qwen/Qwen3.5-0.8B`, trains one epoch with rank 8 / alpha 16 QLoRA,
evaluates the base, adapter, and merged models, then exports 4-bit HQQ MNN.

## Evaluate locally

```powershell
python training/evaluate_model.py `
  --model Qwen/Qwen3.5-0.8B `
  --adapter path/to/adapter `
  --input training/socratic_data/test.jsonl `
  --output reports/tutor-qwen35-v1/adapter.csv
```

Evaluation generates every assistant turn and checks mode adherence, analogy
presence, answer leakage under pressure, one guiding question, clean prose,
and grounding behavior. Grounding and analogy correctness still require manual
review.
