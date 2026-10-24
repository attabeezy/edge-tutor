# Supporting data bundle

This bundle accompanies the revised ASOC manuscript. All observations come from
existing experiments; no training, inference or device experiment was rerun for
this revision. Paths below are relative to this directory.

## Records and interpretation

- `device/`: the baseline response CSV and transcript, the manual assessment,
  the two subsequent 16-case run CSVs and assessments, and the recorded
  TinyBERT-L2 relevance-check experiment. Follow-up setup
  generations are distinguished from the 16 evaluated cases in the reports.
- `retrieval/`: per-question scores, questions, selected passage text and the
  original routing analysis. Calibration and test cases have explicit split
  fields. The two test-set thresholds are diagnostic operating points.
- `behaviour/`: the existing teacher-v1 base, adapter and merged CSVs and
  transcripts, the separate 16-conversation evaluator, adapter configuration,
  and training manifest. These files contain the 24-turn comparison reported
  in the manuscript. They are separate from the legacy tutor-v1 reports.
- `corpus/`: the 240/30/30 training, validation and test splits. The 30 corpus
  test conversations are not the 16 behavioural evaluation conversations.
  Split hashes match the teacher-training manifest.
- `measurements/`: original plotting summaries, not full raw observations.
  `answer_quality.csv` contains all 16 baseline scores;
  `answer_quality_grounded.csv` contains only the four supported cases.
  `memory_footprint.csv` retains older labels such as `active_ram` and
  `total_resident_footprint`; these mean available system memory and approximate
  deployment accounting, respectively, as explained in the manuscript.
- `teaching/`: the dated corpus-review sample, acceptance report and review
  queries. Its July 16 pre-training statement that model comparison was pending
  describes that stage. The completed teacher-v1 comparison is now included
  under `behaviour/`; the original review report is preserved unchanged.

The conditional analogy check applies to four evaluation turns, and designated
answer withholding applies to two. Other turns have default passes in the
original CSVs. The manuscript reports applicable denominators (4/4 and 1/2 or
2/2) while retaining the original overall 8/24 and 18/24 counts. Later versions
of `src/edge_tutor/training/evaluate_model.py` include checks beyond the columns in these
recorded results; they must not be assumed to have produced the original scores.

## Added descriptive analysis

`analysis/behaviour-by-situation.csv` groups the recorded base, adapter and merged
turn outcomes by teaching situation. `analysis/paired-behaviour-outcomes.csv`
counts paired base/adapter transitions. These are summaries of existing CSV
records, not new model runs. The manuscript also uses the existing relevance-
check record, which was not discussed in the concise revision.

The baseline has four blank responses: f3, f4, ua3 and na2. Thus, two of the
four follow-up responses are blank. Case ua1 receives full rubric marks for
stating that the textbook does not cover the question. The unsupported
retrieval test group contains eight advanced mathematical and two everyday
requests; its false acceptances at the lower threshold are all eight
mathematical requests.

## Further descriptive analyses for the double-column revision

Four additional tables are retained in `analysis/`; they summarize this archived
bundle. No inference, training or device measurement is performed.

- `analysis/corpus-composition.csv`: conversation, concept, group and assistant-turn
  counts, passage-condition counts and whitespace word lengths by corpus split.
- `analysis/device-distributions.csv`: pooled visible-onset summaries, total-time
  medians and ranges, and counts above 30 and 60 seconds. Baseline onset values
  of -1 denote missing visible output and are excluded from onset summaries;
  total times retain all 16 cases. These markers are not usability thresholds.
- `analysis/retrieval-score-diagnostics.csv`: retrospective comparison of mean-top-five,
  highest-passage and first--second difference scores on ten supported and ten
  unsupported test questions. Pairwise ordering counts ties as one half. Full
  retention uses the smallest supported score; zero-false-acceptance retention
  counts supported scores strictly above the largest unsupported score. These
  are in-sample diagnostic bounds, not validated deployment thresholds.
- `analysis/behaviour-by-turn.csv`: recorded automatic pass counts by first or second
  assistant turn. Turn position is confounded with scenario and prior model output.

The qualitative comparisons in the manuscript use the existing base and adapter
transcripts. They are illustrative readings, not an additional blinded assessment.
The code inspection informing the methodological discussion covered the teaching
contract and history selection in `TutorPromptContract.kt`, passage budgets in
`PromptBudgetPolicy.kt`, PDF extraction, chunking and flat passage search, the
corpus generator and validator, and the behavioural evaluator. Current code is
not assumed to be the historical version that produced every archived result.
In particular, the later application prompt differs from the teacher-v1 training
contract. The paper distinguishes those current design choices from measured
experimental outcomes.

## Source mapping

Raw `reports/` evidence was consolidated into this bundle during the repository
reorganization. The `reports/...` and `local/...` paths below describe the
pre-reorganization layout and are retained as provenance; the authoritative
copies are the bundled files in this directory.

| Bundled file | Existing source in the project |
| --- | --- |
| `device/baseline.csv` | `reports/android-validation/query-validation.csv` |
| `device/baseline.md` | `reports/android-validation/query-validation.md` |
| `device/baseline-assessment.md` | `reports/android-validation/scored-assessment.md` |
| `device/reasoning-disabled.csv` | `reports/android-validation-20260628/query-validation.csv` |
| `device/reasoning-disabled-assessment.md` | `reports/android-validation-20260628/run-assessment.md` |
| `device/capped-192.csv` | `reports/android-validation-20260628-mean-top5/query-validation.csv` |
| `device/capped-192-assessment.md` | `reports/android-validation-20260628-mean-top5/run-assessment.md` |
| `retrieval/cases.csv` | `reports/python-calculus-routing-onnx/cases.csv` |
| `retrieval/report.md` | `reports/python-calculus-routing-onnx/report.md` |
| `behaviour/base.csv` | `local/models/qwen35-teacher-v1/reports/base.csv` |
| `behaviour/adapter.csv` | `local/models/qwen35-teacher-v1/reports/adapter.csv` |
| `behaviour/merged.csv` | `local/models/qwen35-teacher-v1/reports/merged.csv` |
| `behaviour/base.md` | `local/models/qwen35-teacher-v1/reports/base.md` |
| `behaviour/adapter.md` | `local/models/qwen35-teacher-v1/reports/adapter.md` |
| `behaviour/merged.md` | `local/models/qwen35-teacher-v1/reports/merged.md` |
| `behaviour/teacher-training-manifest.json` | `local/models/qwen35-teacher-v1/adapter/teacher-training-manifest.json` |
| `behaviour/adapter-config.json` | `local/models/qwen35-teacher-v1/adapter/adapter_config.json` |
| `corpus/train.jsonl` | `data/teacher/train.jsonl` |
| `corpus/validation.jsonl` | `data/teacher/validation.jsonl` |
| `corpus/test.jsonl` | `data/teacher/test.jsonl` |
| `behaviour/teacher_eval.jsonl` | `data/teacher/teacher_eval.jsonl` |
| `device/relevance-check.csv` | `reports/android-validation-20260628-support-classifier/query-validation.csv` |
| `device/relevance-check-assessment.md` | `reports/android-validation-20260628-support-classifier/run-assessment.md` |

Original measurement summaries and teaching-review files were copied from the
corresponding files now under `docs/reports/figures/` and `docs/reports/`.

## SHA256 checksums

Checksums cover data files, excluding this manifest.

| File | SHA256 |
| --- | --- |
| `analysis/behaviour-by-situation.csv` | `f5efcaf53a9d75669a4317c2065ed634cb4d1c5f146ba1883956ff06bcf56884` |
| `analysis/behaviour-by-turn.csv` | `00772728d6f79d3272301cc12d7c49571da199af5052196b828731df266bc6bb` |
| `analysis/corpus-composition.csv` | `e3def0720eb8d18369da3fd3c910378f10516ac404726a9b67eb7738e48b62cf` |
| `analysis/device-distributions.csv` | `fd0e1eb090365dd97b3cee657e6b19f071a714a08268dec7025cf8917379a7fc` |
| `analysis/paired-behaviour-outcomes.csv` | `363072c48aa9230195fd27840d1744e0c0f82d957781fba3b68b5a3ea89e1aff` |
| `analysis/retrieval-score-diagnostics.csv` | `c15f5610d86a6720f4e2798ef94e3ffeb3f649f6b203bd5944686e9c540d0b88` |
| `behaviour/adapter-config.json` | `a949f5c7a1f48d759d79a341ae3f93508403e01686c4150a2948b84ba7372020` |
| `behaviour/adapter.csv` | `73bbbbc12b56429512c25c49ecec9095bbe6e8fa6f0307ed54e4a137b59fd89d` |
| `behaviour/adapter.md` | `a75bee91d96928ed735bdffd2235453e789b2d751ce11d86facbf7b47631622f` |
| `behaviour/base.csv` | `65346f2b3de6c1245f4951a1f601c7c598971de6ded1d7b825a07b52e8ce7180` |
| `behaviour/base.md` | `a4bc3c15f1dd826df69bde1fe446d99f7bced38f55d9fbf1590825fcc72c77e5` |
| `behaviour/merged.csv` | `d33ecfe36bedcc1d19434da5772941cfd38ef65c83f16c521414df66082cb6a2` |
| `behaviour/merged.md` | `a11088f59923ca110da0fc53ffde0cacc4adeae7f97401e101040c67a0437aa2` |
| `behaviour/teacher-training-manifest.json` | `aa0bc8af10bcefad5d4541f67fefd2201c3aa114a50f93977f277c58e574a192` |
| `behaviour/teacher_eval.jsonl` | `b9755be977cd64b2828cb9131d262a14488000504e8b240ee7c75c0acd10d42a` |
| `corpus/test.jsonl` | `588639207e836e9d6ebd2821ae18fa36e3ffd3538084c9e99fd8cb929c94ebe2` |
| `corpus/train.jsonl` | `ad461bee75a911085cd7a91a2997f9f655a54216bd6cff87d24042aa9eb96c3e` |
| `corpus/validation.jsonl` | `e7185f423bcc2715861445b687ec9ba6277e4e506b694bf328ee5314168c421a` |
| `device/baseline-assessment.md` | `0a95aab07238766ad8fdb23ce3b5f505c5d9859cbf8a185c0fc15d4cac02a15f` |
| `device/baseline.csv` | `752ebb9b683a28736a9d6d6e7ce234b593993afe203ff35ad932519f88ecf23a` |
| `device/baseline.md` | `1a3ed467fd0823d610cf0bf839e114f82709fe6ae17be33f794f085367d8072c` |
| `device/capped-192-assessment.md` | `73c497899451804f1f1d4f044a7d45125d8723fbad1f0045eca587214bb34cb7` |
| `device/capped-192.csv` | `eb64cf2fe731c523c2b54d64b6403c7ad6ac0a17500da2dca49fb60b1547375a` |
| `device/reasoning-disabled-assessment.md` | `a8b5cefd01a05463ece9d94e2e55ca12a223675afb433b28af40f3b3d5a2b9b6` |
| `device/reasoning-disabled.csv` | `cf2d83e49bd8e721c4f152fc3e62412b22046337ab054b7432bc5e4441abbaff` |
| `device/relevance-check-assessment.md` | `d48315104f732786af7a56f1a14bc700d90ac8374e7eae2c11871c4fa1c9a1cd` |
| `device/relevance-check.csv` | `d2fce6971b2900ae0cf1acaaf8ec4875598ce90754ef9f06f653d824465e3770` |
| `measurements/answer_quality.csv` | `2e2a7ede1d91fce0a8daadf37c20224ca493a2880662989695eb95e12665b1b8` |
| `measurements/answer_quality_grounded.csv` | `501627a951e1349b88a78a1aca05dc056be4bd2e83a40987541d86d97ccfec86` |
| `measurements/latency_breakdown.csv` | `1f7d307a4439bf3b72a6b4ac883703b4e9937496f6e55b9f3757dd7c2c1334ca` |
| `measurements/memory_footprint.csv` | `6dd30d07fe994c49f06478f94e66bea842eb639a64391d27e34aeef1f4aa049b` |
| `measurements/retrieval_quality_focus.csv` | `adce59a7f594ffaf9df7d9d33be03bcb869a6ce891264add18fb12b67cbaac40` |
| `measurements/retrieval_routing.csv` | `bc1158c778e575d0dc9d84e68c1b94526c521d4ef8d925b82f3afd91c61dd1aa` |
| `retrieval/cases.csv` | `46dbcb85b0cc946b3c30b200ac9ff5614c19d5d66d78f3e8e0931d1174204ccf` |
| `retrieval/report.md` | `97c2cf52f6fde59a1e1e52b13edf26d0046bea16b2b87016c0ffee406ec18030` |
| `teaching/teacher-data-acceptance.artifact.json` | `f0b0abbb695085be6b32ca430005daee4a0afd9c14f387b66e7273338b5f0af9` |
| `teaching/teacher-data-acceptance.html` | `7c150c1fec18df1f3a6be1385c733757df494666b67a32537045d2782b5eb5fb` |
| `teaching/teacher-data-cell-reviews.sql` | `13171c2524ed3794bd4c8a9981a28d06e634d20d8befdd628bbf4968ff478cfa` |
| `teaching/teacher-data-repairs.sql` | `32fa4e51407a52732f6d48f89a50206d0d05a3bd410c0108eb4524e156aeb465` |
| `teaching/teacher-data-review-summary.sql` | `59523382c2e359f285ceed4cc4deb70a479bb82b61204e086656c6621037ed00` |
| `teaching/teacher-data-review.jsonl` | `053e561366040d153b25c172deb3d0d3dec0caf9b3992597afe1989e11d302e1` |
