# Applied Soft Computing manuscript

`main.tex` is the journal manuscript. This revision presents three complementary
experiments: Android device operation, textbook support and teaching response
behaviour. All results come from existing experiments. The source was revised
independently of the thesis and IEEE drafts; rebuilding those documents should
not overwrite this manuscript.

## Files

- `main.tex` and `main.pdf`: expanded source and rendered review copy using
  Elsevier's standard double-column CAS class (`cas-dc.cls`).
- `references.bib`: references, with corrected Arctic Embed, MNN-LLM and RAG
  survey author metadata. Numbered citations use `elsarticle-num.bst`.
- `figs/`: existing artwork. Six figures are used in the revised manuscript;
  unused figures remain available as project material.
- `cas-dc.cls`: the supplied Elsevier double-column class; the single-column
  class remains available as template material.
- `data/manifest.md`: source mapping, interpretation notes and SHA256 checksums
  for the supporting bundle, including existing raw device, retrieval and
  behavioural records.
- `highlights.txt`: four separate-file highlights, each under 85 characters.
- `graphical_abstract/`: separate submission artwork.
- `declarations_tool_input.md`: prepared answers for the declarations tool.
- `sample/`: supervisor papers used as writing references (local only, not tracked). No prose was copied.
- `REVISION_NOTES.md`: changes and writing conventions for further editing.

## Build

From this directory, run pdfLaTeX, BibTeX and two further pdfLaTeX passes:

```powershell
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The build uses the class and bibliography files in this directory. It builds
only this paper; it does not run experiments or rebuild the thesis.

## Evidence conventions

- 569.1 MB is approximate deployment accounting, including a 25 MB allowance.
  It is not measured peak application RAM.
- 725–977 MB is Android-reported available system memory.
- The device baseline and two reported runtime refinements each use 16 cases.
  Runtime configurations changed several settings, so the comparisons do not
  isolate individual effects.
- Retrieval uses 12 supported + 8 unsupported calibration questions and
  10 + 10 test questions. Four general-task cases use a separate bypass rule.
  The reported test-score thresholds are diagnostic operating points.
- The 300-conversation corpus is split 240/30/30. Only 240 conversations were
  used for training. The 16-conversation, 24-turn evaluator is separate from
  the 30-conversation corpus test split.
- The behavioural comparison is host-side. Overall adherence remains 8/24
  versus 18/24. Analogy checks apply to four turns; designated-answer
  withholding applies to two. Mobile-export equivalence is not claimed.
- Descriptive summaries of existing behavioural scores appear in `data/analysis/`.
  The existing relevance-check experiment is also supplied under `data/device/`.
- The dated corpus-acceptance report is preserved as an earlier review record.
  The bundle notes identify the subsequent completed teacher-v1 comparison.

## Editorial checks

The expanded manuscript has 20 numbered pages, including references and
appendices, plus a separate highlights page (21 PDF pages total). It uses the
standard double-column CAS layout, without altered font sizes or line spacing.
The source contains six figures, fourteen main-text tables, one appendix table,
42 cited references and a 227-word abstract. Confirm author details and
submission declarations before upload. Generate the required declarations-tool
file and prepare the cover letter and reviewer suggestions. Check the current
journal author guide for administrative requirements.

The further double-column expansion adds research constructs, corpus composition,
individual timing distributions, diagnostic retrieval-score comparisons, selected
response-pair analysis and implications for a combined tutor evaluation. It draws
on the existing code and archived records without rerunning experiments. The
four added descriptive CSVs are checked in under `data/analysis/`.

## Reviewed prose revision

The prose returned in `humanized/humanized-and-paraphrased.md`
has been integrated into `main.tex`, with the corrections recorded in that
directory's `integration-review.md`. The supplied website outputs remain
unchanged. The manuscript declaration identifies Clever Humanizer as a prose
editing tool. Equations, tables, figures, headings, citations and cross-references
retain their original content. `paraphrasing-partitions.md` and
`paraphrasing-map.json` preserve the earlier source snapshot used for the five
external processing rounds; they should not be regenerated over those records.
