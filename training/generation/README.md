# Socratic trace generation

Use `mode_a_prompt.md` and `mode_b_prompt.md` for the first authoring pass. Send
each returned JSON object through `critic_prompt.md`; retain only objects whose
critic result has `accept: true`. Assemble minimal trios with the same
`pair_id`, question, mode, and system prompt while changing only the passage
condition (`relevant`, `irrelevant`, `none`).

The checked-in JSONL is the training source of truth. Model output is
untrusted input: validate the final files with:

```powershell
python training/validate_data.py
```

The validator intentionally does not pretend to prove semantic correctness or
relevance. Those are established by the critic pass and human spot checks.

`training/generate_data.py` automates this author → critic → validate → atomic
install sequence and checkpoints accepted trios for safe resume. It reads the
active provider's key (`DEEPSEEK_API_KEY` by default, `GEMINI_API_KEY` with
`--provider gemini`) from the process environment or the ignored repository
`.env`, then uses a hidden terminal prompt as the fallback.
