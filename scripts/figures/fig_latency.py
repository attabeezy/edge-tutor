"""On-device latency breakdown from the Android validation run.

Source: reports/android-validation/query-validation.csv
        (Qwen3.5-0.8B / 1x800 policy, 16 cases, on-device timings in
        microseconds; visible_ttft_ms == -1 means no visible token was ever
        streamed, i.e. a blank answer).

Emits: reports/figures/latency_breakdown.png
       reports/figures/latency_breakdown.csv
"""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from _style import (ACCENT, CATEGORY_LABELS, INK, PRIMARY, WARN, base_style,
                    finish, REPORTS, OUT, save)
import matplotlib.pyplot as plt

SRC = REPORTS / "android-validation" / "query-validation.csv"
ORDER = ["GROUNDED", "FOLLOW_UP", "UNSUPPORTED_ACADEMIC", "NON_ACADEMIC"]


def load():
    rows = []
    with SRC.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def main():
    base_style()
    rows = load()

    prefill = defaultdict(list)
    decode = defaultdict(list)
    ttft = defaultdict(list)
    total = defaultdict(list)
    for r in rows:
        cat = r["category"]
        prefill[cat].append(int(r["prefill_us"]) / 1e6)   # s
        decode[cat].append(int(r["decode_us"]) / 1e6)     # s
        tt = int(r["visible_ttft_ms"])
        if tt >= 0:
            ttft[cat].append(tt / 1000.0)                 # s
        total[cat].append(int(r["total_ms"]) / 1000.0)    # s

    cats = [c for c in ORDER if c in prefill]
    labels = [CATEGORY_LABELS[c] for c in cats]
    mean_prefill = [float(np.mean(prefill[c])) for c in cats]
    mean_decode = [float(np.mean(decode[c])) for c in cats]
    mean_ttft = [float(np.mean(ttft[c])) if ttft[c] else float("nan") for c in cats]

    # tidy CSV
    with (OUT / "latency_breakdown.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "n_cases", "mean_prefill_s", "mean_decode_s",
                    "mean_visible_ttft_s", "mean_total_s"])
        for c in cats:
            w.writerow([c, len(prefill[c]), round(float(np.mean(prefill[c])), 2),
                        round(float(np.mean(decode[c])), 2),
                        round(float(np.mean(ttft[c])), 2) if ttft[c] else "n/a",
                        round(float(np.mean(total[c])), 2)])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    x = np.arange(len(cats))
    axL.bar(x, mean_prefill, color=PRIMARY, label="Prefill (prompt encode)")
    axL.bar(x, mean_decode, bottom=mean_prefill, color=ACCENT,
            label="Decode (token generation)")
    for i, (p, d) in enumerate(zip(mean_prefill, mean_decode)):
        axL.text(i, p + d + 1.2, f"{p + d:.0f}s", ha="center", va="bottom",
                 fontweight="bold", color=INK, fontsize=11)
    axL.set_xticks(x)
    axL.set_xticklabels(labels, fontsize=11)
    axL.set_ylabel("Seconds (compute)")
    axL.set_title("Where on-device time goes")
    axL.legend(frameon=False, fontsize=10, loc="upper left")
    finish(axL)

    good_ttft = [t for t in mean_ttft if not np.isnan(t)]
    axR.bar(x, [0 if np.isnan(t) else t for t in mean_ttft], color=WARN, width=0.6)
    for i, t in enumerate(mean_ttft):
        axR.text(i, (0 if np.isnan(t) else t) + 0.4,
                 "blank" if np.isnan(t) else f"{t:.0f}s",
                 ha="center", va="bottom", fontsize=10,
                 color=INK if not np.isnan(t) else "#b04a45", fontweight="bold")
    axR.axhline(np.mean(good_ttft), color=INK, ls="--", lw=1.2)
    axR.text(len(cats) - 0.5, np.mean(good_ttft) + 0.3,
             f"mean {np.mean(good_ttft):.0f}s", ha="right", fontsize=9, color=INK)
    axR.set_xticks(x)
    axR.set_xticklabels(labels, fontsize=11)
    axR.set_ylabel("Seconds")
    axR.set_title("Time to first visible token")
    finish(axR)

    fig.suptitle("On-device latency — Qwen3.5-0.8B, Android validation (16 queries)",
                 fontsize=16, fontweight="bold", y=1.03)
    save(fig, "latency_breakdown.png")


if __name__ == "__main__":
    main()
