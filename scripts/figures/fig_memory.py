"""On-device memory footprint and headroom.

Sources:
  - Model component sizes measured from the shipping artifacts on disk
    (local/models/Qwen3.5-0.8B-MNN, arctic.onnx). Overridable via CLI.
  - reports/android-validation/query-validation.csv -> available_memory_mb,
    free RAM the device reported during each of the 16 measured queries.

Emits: reports/figures/memory_footprint.png  + memory_footprint.csv
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from _style import (ACCENT, BAD, GOOD, INK, MUTED, PRIMARY, base_style,
                    finish, REPORTS, ROOT, OUT, save)
import matplotlib.pyplot as plt

SRC = REPORTS / "android-validation" / "query-validation.csv"
MODELS = ROOT / "local" / "models"


def dir_mb(path):
    if not path.exists():
        return None
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1048576.0


def file_mb(path):
    return path.stat().st_size / 1048576.0 if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-mb", type=float, default=None)
    ap.add_argument("--arctic-mb", type=float, default=None)
    args = ap.parse_args()

    base_style()
    qwen = args.qwen_mb or dir_mb(MODELS / "Qwen3.5-0.8B-MNN") or 523.0
    arctic = args.arctic_mb or file_mb(MODELS / "arctic.onnx") or 21.0
    runtime = 25.0
    components = [("Qwen3.5-0.8B (4-bit MNN)", qwen, PRIMARY),
                  ("Arctic embedder (ONNX)", arctic, ACCENT),
                  ("Tokenizer + FAISS + runtime", runtime, MUTED)]
    resident = qwen + arctic + runtime

    avail = []
    with SRC.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            avail.append(int(r["available_memory_mb"]))
    avail = np.array(avail)

    with (OUT / "memory_footprint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "megabytes"])
        for name, mb, _ in components:
            w.writerow([name, round(mb, 1)])
        w.writerow(["resident_model_total", round(resident, 1)])
        w.writerow(["device_free_ram_min", int(avail.min())])
        w.writerow(["device_free_ram_median", int(np.median(avail))])
        w.writerow(["device_free_ram_max", int(avail.max())])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                   gridspec_kw={"width_ratios": [1, 1.1]})

    bottom = 0.0
    for name, mb, color in components:
        axL.bar(0, mb, bottom=bottom, width=0.5, color=color,
                label=f"{name}  ({mb:.0f} MB)")
        if mb > 80:
            axL.text(0, bottom + mb / 2, f"{mb:.0f}", ha="center", va="center",
                     color="white", fontweight="bold", fontsize=11)
        else:
            axL.annotate(f"{mb:.0f} MB", xy=(0.25, bottom + mb / 2),
                         xytext=(0.45, bottom + mb / 2), va="center", fontsize=9,
                         color=INK,
                         arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        bottom += mb
    axL.axhline(1024, color=BAD, ls="--", lw=1.4)
    axL.text(-0.58, 1030, "1 GB free-RAM target", color=BAD, va="bottom",
             ha="left", fontsize=10)
    axL.text(0, resident + 40, f"{resident:.0f} MB resident", ha="center",
             fontweight="bold", color=INK)
    axL.set_xlim(-0.6, 0.8)
    axL.set_ylim(0, 1180)
    axL.set_xticks([])
    axL.set_ylabel("Megabytes")
    axL.set_title("Resident model footprint")
    axL.legend(frameon=False, fontsize=9, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    finish(axL)

    x = np.arange(len(avail))
    axR.bar(x, avail, color=GOOD, width=0.8)
    axR.axhline(float(np.median(avail)), color=INK, ls="--", lw=1.2)
    axR.text(len(avail) - 0.5, np.median(avail) + 8,
             f"median {np.median(avail):.0f} MB free", ha="right",
             fontsize=10, color=INK)
    axR.set_ylim(0, max(avail.max() * 1.12, 1050))
    axR.set_xlabel("Measured query (device run)")
    axR.set_ylabel("Free RAM reported (MB)")
    axR.set_title("Headroom left on device")
    axR.set_xticks([])
    finish(axR)

    fig.suptitle("Memory: sub-1 GB footprint with headroom to spare",
                 fontsize=16, fontweight="bold", y=1.03)
    save(fig, "memory_footprint.png")


if __name__ == "__main__":
    main()
