# EdgeTutor

EdgeTutor is an offline Android tutor for low-memory devices. It retrieves from
locally imported textbooks and runs Qwen3.5-0.8B through MNN-LLM without an
internet connection at runtime.

## Current state

`android/` is the only product application. It supports:

- on-device PDF ingestion;
- Arctic ONNX embeddings and cosine-similarity retrieval;
- separate local indexes for multiple textbooks;
- Room-backed chat sessions;
- streamed MNN generation;
- device validation and performance reports.

The Android prompt contract and the fine-tuning pipeline use one teacher_v1
behavior with clean prose and no route markers. A retrieved passage is used
silently when relevant and ignored when it is not.

## Unified teacher model workflow

Every response gives a short explanation or useful hint, stays on topic, and
ends with exactly one thoughtful question. The corpus balances fresh
explanations, helpful analogies, misconception corrections, stuck/pushback
turns, and topic continuity across four subjects.

Generate and validate a replacement dataset:

```powershell
uv sync
# Add the key once to the ignored root .env file:
# DEEPSEEK_API_KEY=your-key
uv run python -m edge_tutor.training.generate_data --replace
uv run python -m edge_tutor.training.validate_data
uv run pytest -q
```

The generator checks the selected provider key in the process environment,
then the ignored root `.env`, and securely prompts only when neither contains
a key. It checkpoints episode blueprints and individual passage-condition jobs,
repairs only failed conversations, and shows resumable progress with tqdm. The
dataset is replaced only after all 300 traces pass critic and structural checks.

See [docs/training.md](docs/training.md) for training, evaluation, and export
instructions.

## Android development

Generate the local embedding assets:

```powershell
uv run --extra export python scripts/export_onnx.py
```

Build and test:

```powershell
cd android
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
```

See [android/README.md](android/README.md) for local model requirements,
installation, and device validation.

## Repository layout

```text
edge-tutor/
├── android/                  # Android product and on-device runtime
├── src/edge_tutor/
│   ├── training/             # Dataset generation, training, evaluation, and export
│   └── tools/                # ONNX parity and retrieval diagnostics
├── data/
│   ├── teacher/              # Training/validation/test data plus held-out eval sets
│   ├── prompts/              # Author and critic prompts, topic plan
│   └── fixtures/             # Retrieval test fixtures
├── scripts/                  # Documentation builds and device diagnostics
├── tests/                    # Python tests
├── docs/
│   ├── reports/              # Device and host-side evidence (figure source)
│   ├── thesis/               # Thesis LaTeX sources and compiled output
│   └── papers/               # Journal manuscript and templates
├── local/                    # Ignored models, datasets, scratch, and working notes
├── pyproject.toml            # Python project and dependency configuration
├── uv.lock                   # Locked Python dependencies
└── README.md
```

Python supports data preparation, model work, and Android diagnostics. It is not
a second product runtime. Performance and answer-quality claims require Android
device evidence.

## Repository checks

```powershell
uv run pytest -q
pwsh -File scripts/check_repo_hygiene.ps1
```

The ONNX tests additionally require the dependencies in the local virtual
environment.

## License

MIT. See `LICENSE`.
