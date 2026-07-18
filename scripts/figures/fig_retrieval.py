"""Retrieval routing calibration from the local Arctic ONNX benchmark.

Sources:
  - reports/python-calculus-routing-onnx/report.md   (held-out trade-off,
    score ranges, general-task precision)
  - reports/python-calculus-routing-onnx/cases.csv   (per-case expected label
    and mean_top5 similarity)

Story: grounded vs unsupported similarity distributions overlap, so a single
threshold cannot cleanly separate them yet (threshold separation = FAIL). Two
candidate operating points trade grounded recall against false grounding.

Emits: reports/figures/retrieval_routing.png
       reports/figures/retrieval_routing.csv
"""

from __future__ import annotations

import csv

import numpy as np

from _style import (ACCENT, BAD, GOOD, GRID, INK, MUTED, PRIMARY, WARN,
                    base_style, finish, REPORTS, OUT, save)
import matplotlib.pyplot as plt

CASES = REPORTS / "python-calculus-routing-onnx" / "cases.csv"

# Operating points quoted verbatim from report.md held-out trade-off.
OP_RECALL = {"threshold": 0.602162, "recall": 100.0, "false_grounding": 80.0}
OP_PRECISION = {"threshold": 0.675850, "recall": 60.0, "false_grounding": 0.0}
GENERAL_PRECISION = 100.0


def load():
    groups = {"GROUNDED": [], "UNSUPPORTED": [], "GENERAL_TASK": []}
    with CASES.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            exp = r["expected"].strip().upper()
            try:
                s = float(r["mean_top5"])
            except (KeyError, ValueError):
                continue
            groups.setdefault(exp, []).append(s)
    return groups


def main():
    base_style()
    groups = load()
    grounded = np.array(groups.get("GROUNDED", []))
    unsupported = np.array(groups.get("UNSUPPORTED", []))

    with (OUT / "retrieval_routing.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "n", "min_sim", "median_sim", "max_sim"])
        for name, arr in (("GROUNDED", grounded), ("UNSUPPORTED", unsupported)):
            if len(arr):
                w.writerow([name, len(arr), round(arr.min(), 4),
                            round(np.median(arr), 4), round(arr.max(), 4)])
        w.writerow([])
        w.writerow(["operating_point", "threshold", "grounded_recall_pct",
                    "false_grounding_pct"])
        w.writerow(["max_recall", OP_RECALL["threshold"], OP_RECALL["recall"],
                    OP_RECALL["false_grounding"]])
        w.writerow(["min_false_grounding", OP_PRECISION["threshold"],
                    OP_PRECISION["recall"], OP_PRECISION["false_grounding"]])
        w.writerow(["general_task_precision_pct", "", GENERAL_PRECISION, ""])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: similarity strip plot for the two classes + candidate thresholds.
    rng = np.random.default_rng(7)
    for y0, arr, color, name in ((1, grounded, PRIMARY, "Grounded (should retrieve)"),
                                 (0, unsupported, WARN, "Unsupported (should abstain)")):
        jitter = y0 + (rng.random(len(arr)) - 0.5) * 0.28
        axL.scatter(arr, jitter, s=70, color=color, alpha=0.85,
                    edgecolor="white", linewidth=0.8, label=name, zorder=3)
        if len(arr):
            axL.plot([np.median(arr)] * 2, [y0 - 0.2, y0 + 0.2], color=INK, lw=2, zorder=4)
    for op, color, lbl in ((OP_RECALL, GOOD, "max-recall\nthr 0.602"),
                           (OP_PRECISION, BAD, "min-false-ground\nthr 0.676")):
        axL.axvline(op["threshold"], color=color, ls="--", lw=1.6, zorder=2)
        axL.text(op["threshold"], 1.62, lbl, color=color, ha="center",
                 fontsize=9, fontweight="bold")
    axL.set_yticks([0, 1])
    axL.set_yticklabels(["Unsupported", "Grounded"], fontsize=11)
    axL.set_ylim(-0.5, 1.9)
    axL.set_xlabel("Mean top-5 similarity")
    axL.set_title("Score overlap → threshold separation fails")
    axL.legend(frameon=False, fontsize=9, loc="lower left")
    finish(axL)

    # Right: recall vs false-grounding at the two operating points.
    ops = ["Max recall\n(thr 0.602)", "Min false-ground\n(thr 0.676)"]
    recall = [OP_RECALL["recall"], OP_PRECISION["recall"]]
    false_g = [OP_RECALL["false_grounding"], OP_PRECISION["false_grounding"]]
    x = np.arange(len(ops))
    width = 0.36
    axR.bar(x - width / 2, recall, width, color=GOOD, label="Grounded recall")
    axR.bar(x + width / 2, false_g, width, color=BAD, label="False grounding")
    for xi, v in zip(x - width / 2, recall):
        axR.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold")
    for xi, v in zip(x + width / 2, false_g):
        axR.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold")
    axR.set_xticks(x)
    axR.set_xticklabels(ops, fontsize=10)
    axR.set_ylim(0, 112)
    axR.set_ylabel("Percent")
    axR.set_title("The recall / false-grounding trade-off")
    axR.legend(frameon=False, fontsize=9, loc="upper center")
    finish(axR)

    fig.suptitle("Retrieval routing — general-task precision 100%, grounded gate needs calibration",
                 fontsize=15, fontweight="bold", y=1.03)
    save(fig, "retrieval_routing.png")


if __name__ == "__main__":
    main()
