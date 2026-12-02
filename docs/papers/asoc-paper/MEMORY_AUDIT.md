# Independent memory-measurement audit

Date: 2026-10-28

## Conclusion

The retained 725-977 readings measure Android-reported **available system
memory**, not RAM consumed by EdgeTutor or its language model. This follows
from the actual API call, the export path, historical validation code and the
archived device CSV, rather than from the current manuscript's interpretation.
The records inspected do not establish the application's runtime RAM footprint
or peak RAM consumption. Renaming these readings to consumed memory would be
incorrect.

The goal of measuring EdgeTutor's memory consumption is reasonable, but the
existing instrumentation collected a different metric. A new process-memory
measurement is needed to answer that question.

## Evidence chain

Paths in this section are relative to the repository root.

1. `android/app/src/main/java/com/edgetutor/mnn/viewmodel/ChatViewModel.kt`,
   `getAvailableMemoryMB()`, creates `ActivityManager.MemoryInfo`, calls
   `ActivityManager.getMemoryInfo(info)` and returns
   `info.availMem / (1024 * 1024)`. It does not inspect the app's process,
   subtract readings, or query an MNN allocation counter.
2. After generation and answer processing, `ask()` stores this reading in
   `QueryExecutionResult.availableMemoryMb`. This is an end-of-query snapshot,
   not continuous measurement during inference and not a peak measurement.
3. `runValidationSuite()` copies that value into
   `ValidationResult.availableMemoryMb`. The benchmark runner uses the same
   field.
4. `android/app/src/main/java/com/edgetutor/mnn/perf/ValidationSuite.kt`,
   `toCsv()`, exports the value under `available_memory_mb` without conversion
   to app usage.
5. `docs/papers/asoc-paper/data/device/baseline.csv` contains 16 such readings.
   All case IDs and memory values, in order, match the historical file
   `reports/android-mnn/device-pull/validation/query-validation.csv` at commit
   `eeddffe` (June 28, 2026). Other archived validation runs are distinct.
6. Historical `ChatViewModel.kt` at commits `8fad200` and `e3e9b3c`, under
   the former `android-mnn/` directory, also reads `info.availMem`. At
   `e3e9b3c`, the completed-query result and CSV export carry that available
   memory value. The interpretation is therefore not based solely on later
   application changes.
7. `scripts/build_thesis.py`, `make_figures()`, reads the baseline CSV's
   `available_memory_mb` field directly and plots it as available memory.
   This script writes thesis assets; it does not generate the paper's PNG.

Android's API documentation defines `availMem` as available memory on the
system. It also cautions against treating it as an absolute free-memory
quantity because of the kernel's memory management:
[ActivityManager.MemoryInfo](https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo).

## Recomputed observations

The baseline sequence is:

| Case | Available system memory (MiB) |
| --- | ---: |
| g1 | 791 |
| g2 | 725 |
| g3 | 811 |
| g4 | 904 |
| f1 | 889 |
| f2 | 841 |
| f3 | 909 |
| f4 | 837 |
| ua1 | 809 |
| ua2 | 778 |
| ua3 | 909 |
| ua4 | 835 |
| na1 | 916 |
| na2 | 876 |
| na3 | 943 |
| na4 | 977 |

Minimum: 725 MiB. Maximum: 977 MiB. Exact sample median: 858.5 MiB, the
average of 841 and 876. The thesis builder explicitly truncates the median
with `int(np.median(available))`; the paper and chart report 858.

The collector divides bytes by 1,048,576, so MiB is the precise unit even
though code names, exports and plots say MB. Individual readings have already
been truncated to integer MiB at collection time.

## Problems in the existing graphics and terminology

`docs/papers/asoc-paper/figs/Figure_4_available_memory.png` has an axis reading
"Active Physical RAM Utilized (MB)" and an annotation reading
"Median: 858 MB free (>3 GB Free)". These labels conflict with each other.
The utilized label is unsupported by the collection code, and the claim of
more than 3 GB free is unsupported by these observations.

The PNG is a 300-DPI Matplotlib image. I compared the green bar heights with
the baseline sequence: all 14 bars with unobscured tops match those readings
within approximately 0.41 MiB of rasterization error under a common linear
scale. The annotation covers the tops of bars Q11 and Q14, preventing the same
independent height check for those two. This strongly supports that the PNG
plots the available-memory readings. I did not locate its exact generation
script in the inspected working-tree plotting code or local temporary Python
scripts, so the chart's complete generation history is not established.

There is a separate source of misleading terminology in the older figure
generator. At commit `4c042c2` and immediately before the repository
reorganization (`b099654^`), `scripts/figures/fig_memory.py`:

- sums model files on disk with `stat().st_size`;
- adds a hard-coded 25.0 allowance;
- calls the sum `resident` and labels it a resident model footprint;
- separately reads `available_memory_mb` for its device-headroom bars.

Disk file size plus an allowance does not measure resident RAM. The currently
retained `memory_footprint.csv` also uses the labels `active_ram_*` and
`total_resident_footprint`, which invite the same confusion. Its exact later
format differs from the historical generator's output, so that generator
alone does not establish the provenance of every current CSV label.

The retained baseline model directory currently totals 547,648,308 bytes
(522.28 MiB), and `local/models/arctic.onnx` is 22,891,703 bytes (21.83 MiB).
These reproduce the two component sizes in the accounting table. Their sum
plus 25.0 MiB is approximately 569.11 MiB. This supports interpreting the
569.1 figure as approximate deployment accounting, not measured application
RAM. It is not a full measurement of installed application size either.

The current manuscript and data manifest already distinguish deployment
accounting from runtime RAM and identify the 725-977 readings as available
memory. The embedded chart remains inconsistent with that prose.

## Other instrumentation inspected

- `perf/EdgeTutorPerf.kt`, `snapshot()`, logs system `availMem`, `totalMem`
  and `lowMemory`; it does not log process PSS, RSS or private memory.
- `viewmodel/IngestViewModel.kt` uses the same available-system-memory API
  to choose smaller ingestion batches and page windows under pressure.
- The app's JNI bridge returns token counts, timing and completion metadata.
  I found no app-process RAM counter exported through that bridge.
- The log-capture PowerShell script records Logcat; it does not run
  `dumpsys meminfo` or capture an independent app-memory measurement.
- Searches of app sources, project scripts and the inspected retained/local
  report files found no process PSS/RSS series, `dumpsys meminfo` captures,
  `Debug.getMemoryInfo` instrumentation or `/proc` high-water measurements
  that would recover consumption for these historical 16 cases.

This is an absence-of-evidence finding within the inspected repository and
local artifacts, not a claim that no external measurement ever existed.
No experiment or connected-device measurement was run for this audit.

## What the existing data can and cannot support

Supported: the app completed the recorded workload with 725-977 MiB of
Android-reported available system memory at the recorded query endpoints.
These readings describe the device while the app was running.

Not established: the model consumes 725-977 MiB; the app consumes 569.1 MiB;
peak inference RAM is below 1 GiB; or more than 3 GB was available.

Subtracting available memory from an advertised 4 GB does not isolate the
app: the result includes Android, other processes and kernel/system effects.
Even using the kernel-accessible `totalMem` would still produce a system-level
quantity rather than app attribution. An end-of-query reading can also miss
temporary allocations during loading, prefill and decoding.

## Recommended next measurement

For the intended claim, measure **EdgeTutor application RAM (total PSS)**,
alongside system available memory as a separate metric. Android describes PSS
as process RAM accounting that apportions shared pages:
[dumpsys memory diagnostics](https://developer.android.com/tools/dumpsys#meminfo).

A practical independent cross-check is:

```powershell
adb shell dumpsys meminfo -d com.edgetutor.mnn
```

For repeatable validation, collect timestamped process PSS at app idle before
model loading, after model loading and warm-up, during prefill/decoding, and
after each answer. Record all app processes if additional processes are used.
Preserve raw output, app/model version, device/OS, prompt lengths, generated
tokens and sampling interval. Report endpoint PSS separately from the maximum
sampled PSS; a sampled maximum is not a guaranteed instantaneous peak.

In-app instrumentation can use `android.os.Debug.getMemoryInfo()` with
`Debug.MemoryInfo.getTotalPss()`; the latter returns kB and should be explicitly
converted to MiB. This is a different class from
`ActivityManager.MemoryInfo`:
[Debug.MemoryInfo](https://developer.android.com/reference/android/os/Debug.MemoryInfo).

Whole-app PSS includes the UI, managed and native allocations, model/runtime
and other app components. If the question is specifically the model's
incremental cost, compare controlled before/after loading stages and describe
the difference as an estimate; whole-app PSS alone does not attribute memory
to individual components. JVM heap usage alone would miss native MNN and ONNX
allocations and is unsuitable as the sole metric.

For the paper, retain available-memory wording for these historical readings,
correct the contradictory chart labels and use an explicit unit/rounding rule.
If a consumed-memory result is required, replace the chart with a newly
collected process-memory experiment and identify it as a new experiment.

## Changes made during this audit

Only this report was added. Application code, archived measurements, paper
wording and figures were not changed. The previously completed table-font fix
is independent of these findings.
