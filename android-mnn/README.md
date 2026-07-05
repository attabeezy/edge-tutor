# EdgeTutor Android application

This is the only EdgeTutor product runtime. It combines MNN-LLM generation,
Arctic ONNX embeddings, local flat-index retrieval, PDFBox ingestion, and
Room-backed chat sessions.

## Current runtime

| Layer | Implementation |
|---|---|
| Generator | Qwen3.5-0.8B through MNN-LLM |
| Native bridge | `MnnNativeBridge` and `libMNN.so` |
| Embeddings | Arctic Embed XS through ONNX Runtime |
| Retrieval | Normalized vectors in `FlatIndex` |
| Documents | PDFBox Android |
| UI and storage | Android views and Room |

The current app still expects `[TEXTBOOK]` or `[GENERAL]` at the beginning of a
model response. It strips that marker, shows sources only for textbook answers,
and treats malformed output as general knowledge.

The training workspace now targets a different contract: explicit Nudge and
Socratic Explain modes, silent relevance decisions, and no markers. That
contract is not active here yet. Android prompt integration, mode selection, and
removal of the old parser remain required.

## Local assets

These files are ignored by Git and must exist before a complete build.

### Native MNN library

```text
app/src/main/jniLibs/arm64-v8a/libMNN.so
```

The local build is produced from `local/MNN/`. The repository contains a
placeholder README when the library is absent.

### Model package

The current development package is expected at:

```text
local/models/Qwen3.5-0.8B-MNN/
```

Required files:

```text
config.json
llm.mnn
llm.mnn.weight
llm_config.json
tokenizer.txt
```

The Gradle build validates and stages the package under the generated
`mnn_model/` assets directory. On first launch, the app copies it
transactionally to private storage and validates it before initialization.
Keep enough free space for the APK, the extracted model, and runtime working
memory.

Settings also provides Import Model for a development package or recovery from
failed extraction.

Thinking is disabled at initialization and before each measured query. Normal
generation is capped at 192 tokens; warm-up uses a separate 8-token cap.

### Embedding assets

```text
app/src/main/assets/arctic.onnx
app/src/main/assets/vocab.txt
```

Generate them from the repository root:

```powershell
python scripts/export_onnx.py
```

## Build and test

```powershell
cd android-mnn
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
```

Install the debug APK:

```powershell
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $adb install -r app\build\outputs\apk\debug\app-debug.apk
```

## Important source files

| File | Responsibility |
|---|---|
| `llm/MnnNativeBridge.kt` | JNI access to MNN |
| `llm/MnnEngine.kt` | Generation lifecycle and native configuration |
| `llm/PromptSanitizer.kt` | Prompt normalization |
| `llm/ThinkingTagFilter.kt` | Defense against visible reasoning tags |
| `viewmodel/ChatViewModel.kt` | Retrieval, prompt construction, streaming, and persistence |
| `viewmodel/IngestViewModel.kt` | PDF ingestion |
| `viewmodel/AnswerRouteParser.kt` | Legacy marker protocol |
| `perf/ValidationSuite.kt` | Device behavior suite |
| `perf/EdgeTutorPerf.kt` | Structured performance telemetry |

## Device validation

After importing a model and loading a document, debug builds can run prompt
benchmarks and the fixed validation suite.

```powershell
& $adb shell am start -a com.edgetutor.mnn.action.RUN_VALIDATION `
  -n com.edgetutor.mnn/.MainActivity --activity-single-top
```

Reports are written on device under:

```text
Android/data/com.edgetutor.mnn/files/reports/
```

Pull them into a new, dated report directory rather than overwriting an earlier
run:

```powershell
& $adb pull `
  /sdcard/Android/data/com.edgetutor.mnn/files/reports/ `
  reports/android-validation-YYYYMMDD/
```

Useful logs:

```powershell
& $adb logcat EdgeTutorPerf:D MnnEngine:D EdgeTutorJNI:D AndroidRuntime:E *:S
```

Each evidence set should identify the model, device, prompt policy, date, raw
answers, visible first-token latency, total generation time, memory, and manual
scores. Similarity values are diagnostic only.

## Storage and history

- MNN binaries and weights are not committed.
- The native runtime requires normal filesystem paths, so the bundled model is
  copied out of the APK.
- Updating an installed build may preserve a valid private model. Clear app
  data or reinstall when testing changed weights.
- Native conversation state is reset between generations. Multi-turn context is
  rebuilt in the prompt.
- The Room database is `edgetutor_mnn.db`.
