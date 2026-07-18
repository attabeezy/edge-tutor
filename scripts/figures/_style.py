"""Shared plotting style and paths for EdgeTutor update-deck figures.

Every figure script reads durable evidence from ``reports/`` (device runs and
host-side ONNX routing) and writes a PNG plus the tidy CSV behind it into
``reports/figures/``. Keeping the backing CSV next to each PNG means every
number on a slide can be traced to a source file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = REPORTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette tuned to read well on projected slides.
INK = "#1c2733"
MUTED = "#5b6b7b"
GRID = "#dfe6ec"
PRIMARY = "#2f6fed"      # model / measured
ACCENT = "#12b3a6"       # secondary series
WARN = "#e8834e"         # risk / cost
BAD = "#d9534f"          # failure / gap
GOOD = "#3fa863"         # pass / headroom
FILL = "#eef3fb"

CATEGORY_LABELS = {
    "GROUNDED": "Grounded",
    "FOLLOW_UP": "Follow-up",
    "UNSUPPORTED_ACADEMIC": "Unsupported\nacademic",
    "NON_ACADEMIC": "Non-academic",
}


def base_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def finish(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path
