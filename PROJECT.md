# EdgeTutor project status

Last updated: July 5, 2026

## Product

The only product runtime is `android-mnn/`.

- Generator: Qwen3.5-0.8B through MNN-LLM
- Embedder: quantized Arctic Embed XS through ONNX Runtime
- Retrieval: normalized vectors in a local flat index
- Documents: PDFs imported and processed on device
- Target hardware: Samsung SM-A047F-class Android devices
- Default context budget: one retrieved chunk, capped at 800 characters

The app provides Chat, Library, and Settings. It retains multiple textbooks,
keeps their indexes separate, streams responses, stores sessions in Room, and
records native timing and memory telemetry.

## Runtime status

The current Android code still follows the earlier routing contract:

1. retrieve the best available chunk;
2. include it in the generation prompt;
3. require `[TEXTBOOK]` or `[GENERAL]` at the start of the response;
4. remove the marker from visible output;
5. show sources only for textbook-routed answers;
6. treat malformed output as general knowledge.

Similarity is telemetry, not a routing threshold. Previous testing showed that
top-k similarity could not reliably separate supported from unsupported
questions.

This routing contract is being replaced, not extended. The target tutor emits
clean prose and receives its mode from the app:

- Mode A, Nudge;
- Mode B, Socratic Explain.

The new model decides whether a supplied passage is relevant without exposing
that decision in the answer. Android integration for mode selection and the new
prompt contract remains outstanding.

## Completed model tooling

The training workspace now contains:

- a 300-trace bootstrap dataset;
- 150 traces per tutoring mode;
- 100 relevant, 100 irrelevant, and 100 absent-passage traces;
- a JSON schema and deterministic validator;
- Gemini author and critic prompts;
- `generate_data.py` for generation, filtering, resume, and atomic installation;
- turn-level local evaluation;
- a one-epoch rank 8 / alpha 16 QLoRA Colab workflow;
- merge and 4-bit HQQ MNN export steps.

The checked-in bootstrap data is structurally valid. It is not a substitute for
the Gemini-generated, critic-approved dataset. The model has not yet been
trained or validated on device.

## Known evidence

The June 2026 SM-A047F runs established:

- complete on-device PDF ingestion and index persistence;
- stable MNN initialization and streaming;
- median warm visible first-token latency around 12 seconds in the latest run;
- similarity-based routing failure on unsupported questions;
- occasional long or incoherent generations at the old 600-token cap.

Those reports describe the model and prompts used at the time. They are
historical evidence, not claims about the planned Socratic model.

## Next work

1. Run `training/generate_data.py --replace`.
2. Review a sample of accepted traces for factual and analogy quality.
3. Train and compare the base, adapter, and merged models.
4. Export the accepted model to `local/models/Qwen3.5-0.8B-Tutor-MNN/`.
5. Add explicit mode selection and the clean grounding prompt to Android.
6. Remove marker parsing and source-warning behavior after the new contract is
   validated.
7. Run the Android validation suite with a conservative answer-token cap.
8. Preserve the CSV, logs, model identity, prompt policy, device, and scored
   assessment under `reports/`.

## Release gate

A release candidate must demonstrate:

- no answer reveal under pressure in Nudge mode;
- reliable adherence to the app-selected mode;
- no route markers or passage meta-commentary;
- use of relevant context and silent rejection of hard negatives;
- coherent analogies on unseen concepts;
- stable generation, bounded response length, and measured device latency;
- passing Android unit tests and repository hygiene checks.

## Engineering boundaries

- Product behavior belongs in `android-mnn/`.
- Python may generate data, train and evaluate models, export assets, and run
  parity diagnostics.
- Python is not an alternative application runtime.
- Device performance claims must name the model, device, prompt policy, and
  date.
- Run `scripts/check_repo_hygiene.ps1` before pushing.
