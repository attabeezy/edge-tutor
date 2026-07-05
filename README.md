# EdgeTutor

EdgeTutor is an offline Android tutor for low-memory devices. It retrieves from
locally imported textbooks and runs Qwen3.5-0.8B through MNN-LLM without an
internet connection at runtime.

## Current state

`android-mnn/` is the only product application. It supports:

- on-device PDF ingestion;
- Arctic ONNX embeddings and cosine-similarity retrieval;
- separate local indexes for multiple textbooks;
- Room-backed chat sessions;
- streamed MNN generation;
- device validation and performance reports.

The Android app still uses the earlier `[TEXTBOOK]` and `[GENERAL]` routing
protocol. The new fine-tuning pipeline in `training/` replaces that behavior
with two app-selected tutoring modes and clean prose without route markers.
That model has not yet been trained, exported, or integrated into Android.

## Socratic model workflow

The target behavior has two modes:

- `nudge`: help a stuck student take one step without revealing the answer;
- `socratic_explain`: teach a concept through analogy and one guiding question.

Both modes may receive a retrieved passage. They should use it when relevant
and ignore it silently when it is not.

Generate and validate a replacement dataset:

```powershell
# Add the key once to the ignored root .env file:
# GEMINI_API_KEY=your-key
python training/generate_data.py --replace
python training/validate_data.py
python -m pytest tests/test_tutor_dataset.py -q
```

The generator checks `GEMINI_API_KEY` in the process environment, then the
ignored root `.env`, and securely prompts only when neither contains a key. It
runs separate author and critic passes, checkpoints accepted trace trios, and
replaces the dataset only after all 300 traces pass structural validation.

See [training/README.md](training/README.md) for training, evaluation, and
export instructions.

## Android development

Generate the local embedding assets:

```powershell
python scripts/export_onnx.py
```

Build and test:

```powershell
cd android-mnn
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
```

See [android-mnn/README.md](android-mnn/README.md) for local model requirements,
installation, and device validation.

## Repository layout

```text
edge-tutor/
├── android-mnn/             # Android product and on-device runtime
├── training/                # Dataset generation, training, evaluation, and export
│   ├── generation/          # Author and critic prompts
│   └── socratic_data/       # Versioned training, validation, and test data
├── scripts/                 # ONNX export, diagnostics, and device capture tools
├── src/                     # Arctic ONNX parity implementation
├── tests/                   # Python tests and retrieval fixtures
├── reports/                 # Historical device and host-side evidence
├── local/                   # Ignored MNN sources and model files
├── data/                    # Ignored source documents and generated indexes
├── pyproject.toml           # Python project and dependency configuration
├── uv.lock                  # Locked Python dependencies
├── SOCRATIC_TUTOR_PLAN.md   # Tutor-model design and delivery plan
└── README.md
```

Python supports data preparation, model work, and Android diagnostics. It is not
a second product runtime. Performance and answer-quality claims require Android
device evidence.

## Repository checks

```powershell
python -m pytest tests/test_tutor_dataset.py -q
pwsh -File scripts/check_repo_hygiene.ps1
```

The ONNX tests additionally require the dependencies in the local virtual
environment.

## License

MIT. See `LICENSE`.
