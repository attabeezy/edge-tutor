# Thesis sources and revised edition

`THESIS.pdf` is the current compiled thesis. `THESIS.md` is a readable companion
generated from the same chapter sources. The editable LaTeX source is in
`latex/main.tex`; `THESIS.pdf` is the tracked compiled output. Rebuilding
regenerates `main.pdf` inside `latex/` alongside the synchronized `THESIS.pdf`
and `THESIS.md`.

The revised thesis uses 12-point Nimbus Roman No9L body font, A4 pages,
one-and-a-half line spacing, indented paragraphs and a five-chapter structure.
Tables have thin borders around each cell, bold column headings and captions
above, with bold table numbers. Explanatory prose uses ordinary weight.

The revision consolidates unnecessary lists and headings, removes source-code
identifiers and command listings from the manuscript, and describes software
functions in English. Contributions and limitations are presented in proportion
to the evidence. Supporting figures use descriptive labels and retained project
measurements.

The expanded edition has 58 pages in total. Its 26-page methodology develops
the research rationale, relationships between the system components, teaching
approach, use of reference material, preparation of examples and interpretation
of the evaluation. The expansion uses paragraph-based academic discussion
within the existing broad sections and retains the agreed typography and figures.
Each numbered section and subsection contains one continuous prose paragraph;
tables and figures remain separate supporting elements.
The deployment target is defined by self-imposed mobile-resource constraints.
The handset model is identified only in the methodology's evaluation-device
table; the abstract and other chapters describe the adopted resource profile.
The methodology's research-design and application discussion has also been
revised for formal academic expression, consistent tense and evidence-based
interpretation.

The two workflow diagrams come from `docs/diagrams/` when the editable draw.io
sources are present. Those sources use compact portrait layouts, 14-17 point
export lettering and darker arrows and colour fills. In a fresh checkout without
that directory, the build reuses the tracked vector figures in
`docs/papers/asoc-paper/figs/`, rasterizes them for the Markdown companion, and
keeps the LaTeX output vector. The diagrams occupy 66.3% of the text width, with
direct connectors and placement in the text flow so the explanation shares their
pages. Vector PDF exports keep text sharp in print and at high zoom; 300-DPI PNGs
serve the readable Markdown companion.

The evidence reconciliation corrects three discrepancies in earlier editions:

- The 725–977 MB observations are **available system memory**, not memory used.
  The approximate 569.1 MB deployment accounting is separate from peak RAM.
- The manual baseline rubric is correctness, grounding, relevance and clarity,
  with totals of 6, 6, 11 and 8 points. Its total remains 31/128.
- Retrieval distributions combine 22 supported and 18 unsupported observations.
  Threshold trade-offs use ten held-out cases in each group. The four general
  task cases use a separate bypass rule. Latency tables follow the retained CSV.

Build from the repository root with
`uv run --extra docs python scripts/build_thesis.py`. The build requires the
`docs` optional dependencies (Matplotlib, PyMuPDF and ReportLab), plus a LaTeX
installation with pdfLaTeX, BibTeX and the packages declared in the main source. It regenerates
thesis-specific figures, compiles references and contents, checks for overflow
or unresolved references, and synchronizes the PDF and Markdown companion.
The review copy is also written to `local/output/pdf/EdgeTutor_Thesis_Revised.pdf`
(ignored build output).
