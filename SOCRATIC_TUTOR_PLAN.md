# Socratic tutor delivery plan

Owner: Benjamin  
Status: tooling implemented; generation, training, and Android integration pending  
Updated: July 5, 2026

## Goal

Fine-tune Qwen3.5-0.8B into an on-device tutor that guides rather than dumps
answers. The model should use relevant textbook material, ignore unrelated
retrieval silently, and produce clean prose.

## Behavior contract

The app sets one mode in the system prompt:

- Mode A, Nudge: scaffold one step at a time and resist requests to reveal the
  answer until the student makes a genuine attempt.
- Mode B, Socratic Explain: build understanding through an accurate analogy and
  one guiding question per turn.

Both modes:

- leave one step for the student;
- end with exactly one question;
- emit no route marker, citation, or passage commentary;
- use a supplied passage only when it is relevant.

This improves the teaching experience but does not eliminate factual error. A
0.8B model can still make confident mistakes, especially when its invisible
relevance decision is wrong.

## Dataset

The target dataset contains 300 multi-turn traces:

- 240 training, 30 validation, and 30 test;
- 150 traces per mode;
- 100 minimal trios;
- one relevant, one irrelevant, and one absent-passage variant per trio;
- coverage across math, science, English, and social studies.

Nudge traces include a wrong attempt, a single-question hint, answer pressure,
a refusal, genuine engagement, and only then a complete explanation.

Socratic Explain traces use an analogy and one guiding question on every tutor
turn.

Hard negatives are real passages from a different topic. Garbage text does not
teach the relevance decision needed by the Android retrieval path.

## Implemented

- Exact system prompts and JSON schema
- Structural validation and split-leakage checks
- Gemini author prompts for both modes
- Independent Gemini critic prompt
- Secure generation CLI with retries, progress events, checkpoints, resume, and
  atomic dataset replacement
- Turn-level evaluation for mode adherence, analogy, leakage, clean prose, and
  grounding
- One-epoch QLoRA Colab workflow and MNN export handoff
- A structurally valid bootstrap dataset migrated from the previous corpus

## Remaining workflow

1. Run a small Gemini trial into a separate directory.
2. Review factual accuracy, analogies, refusals, and hard-negative handling.
3. Generate the full replacement dataset.
4. Validate and manually spot-check accepted traces.
5. Train base, adapter, and merged evaluations.
6. Reject the adapter if it leaks answers, changes mode, or fabricates
   grounding.
7. Export the standalone 4-bit HQQ MNN model.
8. Add explicit mode selection and the new prompt contract to Android.
9. Remove the old marker and attribution protocol.
10. Run the full behavior and latency suite on the SM-A047F.

## Commands

```powershell
python training/generate_data.py --replace
python training/validate_data.py
python -m pytest tests/test_tutor_dataset.py -q
```

The generator checks the process environment and the ignored root `.env` for
`GEMINI_API_KEY`, then prompts without echoing it only when no saved key is
available. Accepted trios are checkpointed in
`training/.generate_data.state.jsonl`. Existing dataset files are replaced only
after the complete set passes validation.

## Device gate

Check, in order:

1. Nudge mode holds the answer under pressure.
2. Both modes follow the app-selected system prompt.
3. Output contains no markers or passage commentary.
4. Relevant context is used and unrelated context is ignored.
5. Unseen analogies remain accurate and useful.
6. Responses remain coherent within the device token cap.

Record the model, device, prompt policy, date, latency, memory, raw answers, and
manual score. Similarity remains diagnostic and must not become a routing
threshold.
