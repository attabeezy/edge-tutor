"""Regenerate every update-deck figure from durable reports/ evidence.

    python scripts/figures/make_all.py

Each module writes a PNG plus the tidy CSV behind it into reports/figures/.
"""

from __future__ import annotations

import fig_latency
import fig_memory
import fig_quality
import fig_retrieval


def main():
    fig_latency.main()
    fig_memory.main()
    fig_quality.main()
    fig_retrieval.main()


if __name__ == "__main__":
    main()
