# Manuscript revision

## Reviewed external prose editing

The final prose returned through Clever Humanizer and its paraphraser has been
integrated from `humanized/humanized-and-paraphrased.md`. All
146 paragraphs were matched uniquely against the source snapshot, and their
protected marker sequences were checked before restoring LaTeX. The humanized-only
version and both supplied final-review records were left unchanged.

The integration review records 32 phrase-level corrections for meaning, model
attribution, grammar and typography. Examples include restoring "adapted" in
place of ambiguous "revised" model labels, stating that inter-rater agreement
was unmeasured, preserving the fixed student-message design, distinguishing
automatic pass counts from educational success, and describing a history limit
as at most 400 characters rather than exactly 400. No experimental result was
changed. Numeric differences in the returned prose were equivalent number-word
conversions or range punctuation.

The standard double-column preset remains in use. The rebuilt manuscript has
20 numbered pages plus the highlights page (21 PDF pages total), and its abstract
contains 227 whitespace-separated words. Tables, figures, displayed equations,
inline mathematics, headings, labels, citations, references and emphasised terms
retain their original content. The AI-assisted-writing declaration now names
Clever Humanizer. The earlier source and PDF are preserved in
`tmp/asoc-paraphrase-integration/`. The partition files remain the original
processing snapshot, not a new set of batches for the revised manuscript.

## Double-column layout

The manuscript now uses Elsevier's standard double-column CAS class (`cas-dc`).
The initial double-column conversion had 15 numbered pages plus one separate
highlights page (16 PDF pages total). Figures and single-column tables
were fitted to the column width; the experiment overview remains a spanning
table. Font sizes and line spacing follow the supplied class.

## Further double-column research expansion

The manuscript now has 20 numbered pages plus the separate highlights page
(21 PDF pages total), retaining the standard `cas-dc` layout. About 4,300 words
were added without changing the font, margins or line spacing. There are six
figures, fourteen main-text tables and one appendix table.

- Added definitions of the research constructs and the units of comparison.
- Inspected the current conversation contract, history selection, passage budgets,
  document pipeline, corpus preparation and behavioural evaluator. The discussion
  connects those choices to context sufficiency and experimental control, without
  presenting a software implementation report or assuming current code produced
  historical observations.
- Counted 629 assistant turns across the corpus, including 504 training turns;
  documented grouped concept separation, response lengths and passage conditions.
- Added median and range summaries for total device time and clarified missing
  visible-onset values. The existing 15.29 s category-averaged baseline onset is
  retained with an explicit label; the pooled mean over 12 visible outputs is
  14.76 s. Four blank cases have no onset measurement.
- Compared existing mean-top-five, top-passage and first--second difference scores.
  These are retrospective diagnostics on the same test questions, not new model
  experiments, independent validation or a selected replacement routing policy.
- Added first/second-turn counts and illustrative response-pair readings addressing
  complete endings, correct explanations, usable hints and sound analogy mappings.
  These readings are not presented as a blinded human evaluation.
- Added an academic discussion of context selection and a combined tutor assessment.
  No new learning-outcome, deployment-equivalence or causal claims are made.

The helper script that produced the four added descriptive CSVs in
`data/analysis/` is not tracked in this repository. The data manifest explains
their definitions and includes their
checksums. No training, inference or device experiment was rerun. The original
double-column source and PDF were copied to `tmp/asoc-expansion/` before editing.

## Expansion for the technical-paper submission

The preceding expansion used Elsevier's supplied standard single-column CAS layout.
The publisher's template README describes both single- and double-column
classes as accepted submission formats. This is a layout choice, not a claim
that ASOC mandates a single-column manuscript. The author-guide wording verified
in Chrome is “technical papers (20–30 pages, at most 50 pages)”.

The expanded version develops the research motivation, comparisons with related
work, source-coverage conditions, teaching-data design, experimental procedures
and interpretation. It adds descriptive breakdowns of the recorded results:
selected retrieval cases, teaching-situation counts and paired turn outcomes.
It also discusses the previously recorded TinyBERT-L2 relevance check. No
training, inference or device experiment was rerun.

That single-column version had 20 numbered pages plus one separate highlights page. It
contains six figures, eleven main-text tables and one appendix table.
Typography and spacing follow the standard class.

Two baseline descriptions were corrected against the raw responses: f3 and f4
are the two blank follow-ups (the other blanks are ua3 and na2); ua1 states that
the textbook does not cover the question. The retrieval test negatives include
eight advanced mathematical and two everyday requests, rather than ten
unsupported academic questions.

The prose keeps the focus on research questions, methodological choices,
observations and their interpretation. Application implementation details,
build instructions and record-maintenance discussion were removed from the
article narrative. The concise version was preserved in the working review
materials before expansion.


The revision follows the supervisor examples in `sample/`: state the problem,
explain the method in sequence, report the results directly and discuss their
meaning. The prose is original; no passages were copied from those papers.

## Main changes

- Rewrote every narrative section with shorter sentences and familiar wording.
- Replaced the single combined-system framing with three complementary
  experiments on device operation, textbook support and response behaviour.
- Retained the measured results and moved repeated qualifications into the
  methods and limitations discussion. No experiments were rerun.
- Distinguished the 240 training conversations from the full 300-conversation
  corpus and the separate 16-conversation, 24-turn behavioural evaluation.
- Described the evaluated 128-token mean-pooling encoder configuration without
  extending its result to all dense-retrieval systems.
- Corrected the conditional check denominators using existing result files:
  analogy 4/4; answer withholding base 1/2, adapted and merged 2/2. Overall
  adherence remains 8/24 versus 18/24.
- Removed repeated table/figure presentations and moved the 16 baseline case
  scores to Appendix B. The manuscript uses six figures.
- Added an early experiment table and included existing raw result files,
  corpus splits and teacher-model provenance in the supporting bundle.
- Preserved the dated pre-training corpus-review report, with a note explaining
  that the subsequent teacher-v1 comparison is supplied separately.
- Corrected author metadata for the Arctic Embed, MNN-LLM and RAG survey
  references against their original arXiv records.
- Added a dedicated pdfLaTeX/BibTeX build sequence for this manuscript.

## Style choices for further edits

Use direct subjects and verbs: “The application stores conversations locally”
in place of abstractions about persistence or execution boundaries. Introduce
necessary terms where the method uses them. Keep one main purpose per
paragraph. Describe observations before interpreting them, and state a
limitation once in the most useful place. Prefer “fine-tuning”, “response
rules”, “tested phone” and “textbook support” to heavier synonyms.

## External sources used for metadata correction

- https://arxiv.org/abs/2405.05374
- https://arxiv.org/abs/2506.10443
- https://arxiv.org/abs/2312.10997

## Review-format condensation (December 2026)

The article was reformatted for review and shortened to the author guide's
technical-paper range (20–30 pages). Layout: standard single-column `cas-sc`,
11pt, 1.1 line spacing, 43 mm side margins (fewer than 90 characters per line),
figures and tables placed near their text and never beyond their own section.
The article now has 20 numbered pages plus the highlights page.

Prose was condensed throughout; no result, number or citation changed (all 42
cited works remain). The appendices, corpus-composition and response-time
distribution tables, the relevance-classifier detail and the selected response
pairs moved to `supplementary.tex`. Device specifications moved into the
methods text, and the two response-time tables were merged. The full-length
source is kept as `main_long_version.tex`.
