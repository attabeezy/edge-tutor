"""Answer-quality rubric scores from the scored device assessment.

Source: reports/android-validation/scored-assessment.md
        Each of 16 cases scored 0-2 on Correctness, Grounding, Relevance,
        Clarity. This is the Qwen3.5-0.8B / 1x800 *baseline* (marker-routing
        runtime), so weak scores are the motivation for the fine-tuning phase,
        not a shipped result.

Emits: reports/figures/answer_quality.png
       reports/figures/answer_quality.csv
"""

from __future__ import annotations

import csv
import re

import numpy as np

from _style import (ACCENT, BAD, GOOD, GRID, INK, MUTED, PRIMARY, WARN,
                    base_style, finish, REPORTS, OUT, save)
import matplotlib.pyplot as plt

SRC = REPORTS / "android-validation" / "scored-assessment.md"
DIMS = ["Correctness", "Grounding", "Relevance", "Clarity"]
CAT_ORDER = ["Grounded", "Follow-up", "Unsupported academic", "Non-academic"]

ROW = re.compile(r"^\|\s*([a-z]+\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|")


def load():
    cases = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if m:
            cid, cat, c, g, r, cl = m.groups()
            cases.append((cid, cat.strip(), int(c), int(g), int(r), int(cl)))
    return cases


def main():
    base_style()
    cases = load()
    assert cases, "no scored rows parsed"

    # per-category mean per dimension
    by_cat = {cat: [] for cat in CAT_ORDER}
    for cid, cat, c, g, r, cl in cases:
        by_cat.setdefault(cat, []).append((c, g, r, cl))

    arr = np.array([[c, g, r, cl] for _cid, _cat, c, g, r, cl in cases])
    with (OUT / "answer_quality.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "category", *DIMS])
        for cid, cat, c, g, r, cl in cases:
            w.writerow([cid, cat, c, g, r, cl])
        w.writerow([])
        w.writerow(["TOTAL_of_32_per_dim", "", *arr.sum(axis=0).tolist()])
        w.writerow(["overall_pct_of_128", "",
                    round(100 * arr.sum() / (len(cases) * 8), 1)])

    cats = [c for c in CAT_ORDER if by_cat.get(c)]
    means = np.array([np.mean(by_cat[c], axis=0) for c in cats])  # cats x 4

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    x = np.arange(len(cats))
    width = 0.2
    colors = [PRIMARY, ACCENT, GOOD, WARN]
    for j, dim in enumerate(DIMS):
        axL.bar(x + (j - 1.5) * width, means[:, j], width, color=colors[j], label=dim)
    axL.set_xticks(x)
    axL.set_xticklabels(cats, fontsize=10)
    axL.set_ylim(0, 2.15)
    axL.set_yticks([0, 1, 2])
    axL.set_ylabel("Mean rubric score (0–2)")
    axL.set_title("Baseline quality by query type")
    axL.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    finish(axL)

    # Right: overall attainment per dimension out of 2.0
    dim_mean = np.array([[c, g, r, cl] for _cid, _cat, c, g, r, cl in cases]).mean(axis=0)
    y = np.arange(len(DIMS))[::-1]
    axR.barh(y, [2] * len(DIMS), color=GRID, height=0.55)
    axR.barh(y, dim_mean, color=PRIMARY, height=0.55)
    for yi, dm, name in zip(y, dim_mean, DIMS):
        axR.text(2.02, yi, f"{dm:.2f}/2", va="center", fontsize=10, color=INK, fontweight="bold")
        axR.text(0.03, yi + 0.34, name, va="bottom", fontsize=10, color=INK)
    overall = dim_mean.mean() / 2 * 100
    axR.set_yticks([])
    axR.set_xlim(0, 2.4)
    axR.set_xticks([0, 1, 2])
    axR.set_title(f"Overall: {overall:.0f}% of rubric ceiling")
    axR.margins(y=0.15)
    finish(axR)

    fig.suptitle("Answer quality — baseline runtime signals the fine-tuning gap",
                 fontsize=16, fontweight="bold", y=1.03)
    save(fig, "answer_quality.png")


if __name__ == "__main__":
    main()
