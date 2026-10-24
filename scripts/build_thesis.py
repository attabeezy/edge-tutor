"""Build the revised thesis and its readable companion from one LaTeX source.

Figures use retained project measurements. This script intentionally writes only
thesis assets; it does not replace shared report figures or their source data.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "docs" / "thesis"
SOURCE = THESIS / "latex"
PAPER_DATA = ROOT / "docs" / "papers" / "asoc-paper" / "data"
REPORT_FIGURES = ROOT / "docs" / "reports" / "figures"
DIAGRAMS = ROOT / "docs" / "diagrams"
FALLBACK_DIAGRAMS = {
    "system_architecture": ROOT / "docs" / "papers" / "asoc-paper" / "figs" / "Figure_1_system_architecture.pdf",
    "teacher_pipeline": ROOT / "docs" / "papers" / "asoc-paper" / "figs" / "Figure_2_teacher_pipeline.pdf",
}
FIGURES = SOURCE / "figures"
CHAPTERS = [
    "ch1_introduction.tex", "ch2_literature_review.tex", "ch3_methodology.tex",
    "ch4_results_discussion.tex", "ch5_conclusion.tex", "appendices.tex",
]
BLUE, GREEN, ORANGE, GREY = "#2563a0", "#287c63", "#c16c32", "#657080"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(FIGURES / name, THESIS / "figures" / name)


def chart_style():
    font_path = Path("C:/Windows/Fonts/times.ttf")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        family = "Liberation Serif"
    plt.rcParams.update({
        "font.family": family, "font.size": 12, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelsize": 12,
        "legend.fontsize": 10, "figure.dpi": 150,
    })


def sync_diagrams():
    if DIAGRAMS.is_dir():
        from render_thesis_diagrams import render_diagrams

        render_diagrams()
        return

    import pymupdf

    for name, source in FALLBACK_DIAGRAMS.items():
        if not source.exists():
            raise FileNotFoundError(f"Missing diagram source: {source}")
        shutil.copy2(source, FIGURES / f"{name}.pdf")
        document = pymupdf.open(source)
        try:
            document[0].get_pixmap(matrix=pymupdf.Matrix(300 / 72, 300 / 72)).save(
                str(THESIS / "figures" / f"{name}.png")
            )
        finally:
            document.close()


def make_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    (THESIS / "figures").mkdir(parents=True, exist_ok=True)
    chart_style()
    device = records(PAPER_DATA / "device" / "baseline.csv")
    available = np.array([int(r["available_memory_mb"]) for r in device])
    assert len(available) == 16
    assert (available.min(), int(np.median(available)), available.max()) == (725, 858, 977)

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    values = [522.3, 21.8, 25.0]
    bars = ax.barh([2, 1, 0], values, color=[BLUE, GREEN, GREY], height=0.55)
    ax.set_yticks([2, 1, 0], ["Generative model", "Text encoder", "Supporting allowance"])
    for bar, value in zip(bars, values):
        ax.text(value + 8, bar.get_y() + bar.get_height()/2, f"{value:.1f} MB", va="center")
    ax.set_xlim(0, 650)
    ax.set_xlabel("Approximate deployment accounting (MB)")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "thesis_footprint.png")

    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.bar(np.arange(1, 17), available, color=GREEN, width=0.65)
    ax.axhline(np.median(available), color=GREY, linestyle="--", label="Median: 858 MB available")
    ax.set(ylim=(0, 1150), xlabel="Baseline evaluation case", ylabel="Available system memory (MB)")
    ax.set_xticks(np.arange(1, 17))
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, "thesis_available_memory.png")

    latency = records(REPORT_FIGURES / "latency_breakdown.csv")
    names = ["Textbook\nsupported", "Follow-up\ndialogue", "Unsupported\nacademic", "Non-academic"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    prefill = np.array([float(r["mean_prefill_s"]) for r in latency])
    decode = np.array([float(r["mean_decode_s"]) for r in latency])
    ax.bar(x, prefill, color=BLUE, width=0.56, label="Prompt processing")
    ax.bar(x, decode, bottom=prefill, color=GREEN, width=0.56, label="Output generation")
    ax.set_xticks(x, names)
    ax.set_ylabel("Mean native processing time (seconds)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "thesis_latency.png")

    routing = records(PAPER_DATA / "retrieval" / "cases.csv")
    groups = [[float(r["mean_top5"]) for r in routing if r["expected"] == label]
              for label in ["GROUNDED", "UNSUPPORTED"]]
    assert [len(g) for g in groups] == [22, 18]
    held = [r for r in routing if r["split"] != "calibration" and r["expected"] in ("GROUNDED", "UNSUPPORTED")]
    counts = [sum(r["expected"] == label for r in held) for label in ("GROUNDED", "UNSUPPORTED")]
    assert counts == [10, 10], counts
    for threshold, expected in [(0.602162, (10, 8)), (0.675850, (6, 0))]:
        # Stored report thresholds are rounded to six decimals.
        accepted = tuple(sum(float(r["mean_top5"]) >= threshold - 0.0000005
                             for r in held if r["expected"] == label)
                         for label in ("GROUNDED", "UNSUPPORTED"))
        assert accepted == expected, (threshold, accepted)
    fig, ax = plt.subplots(figsize=(8, 3.7))
    rng = np.random.default_rng(42)
    for y, values, color in zip([1, 0], groups, [GREEN, ORANGE]):
        ax.scatter(values, y + rng.uniform(-0.10, 0.10, len(values)), s=40, color=color)
        ax.plot([np.median(values)] * 2, [y-0.2, y+0.2], color="black", linewidth=1.5)
    ax.axvspan(0.6022, 0.6666, color=GREY, alpha=0.12, label="Overlapping score range")
    ax.set_yticks([0, 1], ["Unsupported\nacademic (18)", "Textbook\nsupported (22)"])
    ax.set(xlim=(0.46, 0.77), ylim=(-0.45, 1.45), xlabel="Average similarity of the five highest-ranked passages")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "thesis_similarity.png")

    quality_text = (PAPER_DATA / "device" / "baseline-assessment.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\|\s*([a-z]+\d+)\s*\|\s*([^|]+)\|\s*(\d)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|", quality_text, re.M)
    assert len(rows) == 16
    totals = np.array([[int(x) for x in r[2:]] for r in rows]).sum(axis=0)
    assert totals.tolist() == [6, 6, 11, 8]
    means = np.array([np.mean([[int(x) for x in r[2:]] for r in rows if r[1].strip() == category], axis=0)
                      for category in ["Grounded", "Follow-up", "Unsupported academic", "Non-academic"]])
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (dim, color) in enumerate(zip(["Correctness", "Grounding", "Relevance", "Clarity"], [BLUE, GREEN, ORANGE, GREY])):
        ax.bar(x + (j-1.5)*0.18, means[:, j], width=0.18, label=dim, color=color)
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 2.4), ylabel="Mean manual score (zero to two)")
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.legend(ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "thesis_baseline_quality.png")

    sync_diagrams()


def compile_pdf():
    local_bin = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64"
    pdflatex = shutil.which("pdflatex") or str(local_bin / "pdflatex.exe")
    bibtex = shutil.which("bibtex") or str(local_bin / "bibtex.exe")
    env = os.environ.copy()
    env["PATH"] = str(Path(pdflatex).parent) + os.pathsep + env.get("PATH", "")
    log_dir = ROOT / "local/tmp/pdfs"
    log_dir.mkdir(parents=True, exist_ok=True)
    commands = [[pdflatex, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "main.tex"],
                [bibtex, "main"],
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "main.tex"],
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "main.tex"]]
    for i, command in enumerate(commands):
        print(f"Compilation pass {i+1}/{len(commands)}", flush=True)
        result = subprocess.run(command, cwd=SOURCE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (log_dir / f"thesis-build-{i+1}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            print((result.stdout + result.stderr)[-6000:])
            raise RuntimeError(f"Compilation failed; see thesis-build-{i+1}.log")
    log = (SOURCE / "main.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"Overfull \\[hv]box|undefined references|Citation .* undefined", log):
        raise RuntimeError("Layout or reference warning remains in main.log")
    shutil.copy2(SOURCE / "main.pdf", THESIS / "THESIS.pdf")
    output = ROOT / "local/output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE / "main.pdf", output / "EdgeTutor_Thesis_Revised.pdf")


def markdown_companion():
    bbl = (SOURCE / "main.bbl").read_text(encoding="utf-8")
    keys = re.findall(r"\\bibitem(?:\[[^]]*\])?\{([^}]+)\}", bbl)
    citation_numbers = {key: i+1 for i, key in enumerate(keys)}
    label_numbers = {}
    aux = (SOURCE / "main.aux").read_text(encoding="utf-8")
    for label, number in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux):
        label_numbers[label] = number

    def plain(text):
        text = re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(str(citation_numbers[k]) for k in m[1].split(",")) + "]", text)
        text = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_numbers[m[1]], text)
        text = re.sub(r"\\shortstack\{([^{}]*)\}", lambda m: m[1].replace("\\\\", " "), text)
        text = text.replace(r"\%", "%").replace(r"\&", "&").replace("~", " ")
        for _ in range(5):
            text = re.sub(r"\\(?:textbf|emph|textit|textsc|url|mbox)\{([^{}]*)\}", r"\1", text)
        text = text.replace("``", '"').replace("''", '"')
        text = re.sub(r"(?<!-)--(?!-)", "-", text)
        text = text.replace(r"\,", ",")
        text = re.sub(r'\\"\{([A-Za-z])\}', lambda m: unicodedata.normalize("NFC", m[1] + "\u0308"), text)
        text = re.sub(r"\\u\{([A-Za-z])\}", lambda m: unicodedata.normalize("NFC", m[1] + "\u0306"), text)
        return text.strip()

    def table(match):
        block = match[0]
        caption = re.search(r"\\caption\{([^}]+)\}", block)[1]
        label_match = re.search(r"\\label\{([^}]+)\}", block)
        number = label_numbers.get(label_match[1], "") if label_match else ""
        content = re.search(r"\\begin\{tabularx\}\{\\linewidth\}\{[^\n]*\}\n(.*?)\\end\{tabularx\}", block, re.S)[1]
        content = re.sub(r"\\shortstack\{([^{}]*)\}", lambda m: m[1].replace("\\\\", " "), content)
        content = content.replace(r"\hline", "")
        rows = ["| " + " | ".join(plain(cell) for cell in row.split(" & ")) + " |"
                for row in content.split("\\\\") if row.strip()]
        columns = rows[0].count("|")-1
        rows.insert(1, "| " + " | ".join(["---"] * columns) + " |")
        return f"\nTable {number}: {plain(caption)}\n\n" + "\n".join(rows) + "\n"

    def figure(match):
        block = match[0]
        name = re.search(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", block)[1]
        caption = re.search(r"\\caption\{([^}]+)\}", block)[1]
        label = re.search(r"\\label\{([^}]+)\}", block)[1]
        return f"\n![{plain(caption)}]({name.replace(".pdf", ".png")})\n\nFigure {label_numbers[label]}: {plain(caption)}\n"

    abstract_text = (SOURCE / "frontmatter.tex").read_text(encoding="utf-8")
    abstract = abstract_text.split(r"\chapter*{ABSTRACT}")[1].split(r"\chapter*{ACKNOWLEDGEMENTS}")[0]
    abstract = re.sub(r"\\addcontentsline\{[^}]+\}\{[^}]+\}\{[^}]+\}", "", abstract)
    abstract = re.sub(r"\\vspace\{[^}]+\}|\\noindent", "", abstract)
    out = ["# Edge Intelligent Tutor for On-Device Learning\n",
           "Authors: Noamesi Mary Pomaah (1893322), Takyi Michael (1895422), Attabra Benjamin Ekow (1886422), Group 12.\n",
           "Kwame Nkrumah University of Science and Technology. BSc. Telecommunication Engineering. September 2026.\n",
           "Supervisor: Ing. Dr. Francisca Adoma Acheampong.\n",
           "## Abstract\n", plain(abstract)]
    chapter = 0
    appendix = False
    for filename in CHAPTERS:
        text = (SOURCE / filename).read_text(encoding="utf-8")
        text = re.sub(r"\\begin\{thesistable\}.*?\\end\{thesistable\}", table, text, flags=re.S)
        text = re.sub(r"\\begin\{figure\}\[[^]]*\].*?\\end\{figure\}", figure, text, flags=re.S)
        text = text.replace(r"\clearpage", "")
        if r"\appendix" in text:
            appendix = True
            chapter = 0
            text = text.replace(r"\appendix", "")
        def chapter_title(m):
            nonlocal chapter
            chapter += 1
            prefix = f"Appendix {chr(64+chapter)}" if appendix else str(chapter)
            return f"## {prefix}. {m[1].title()}"
        text = re.sub(r"\\chapter\{([^}]+)\}", chapter_title, text)
        text = re.sub(r"\\section\{([^}]+)\}", r"### \1", text)
        text = re.sub(r"\\subsection\{([^}]+)\}", r"#### \1", text)
        out.append(plain(text))
    out.append("## References\n")
    for number, item in enumerate(re.split(r"\\bibitem(?:\[[^]]*\])?\{[^}]+\}", bbl)[1:], 1):
        item = item.split(r"\end{thebibliography}")[0]
        item = re.sub(r"\\(?:newblock|relax)|\\penalty\d+|\\hskip[^\n]*", " ", item)
        item = item.replace(r"\BIBentrySTDinterwordspacing", "").replace(r"\BIBentryALTinterwordspacing", "")
        item = re.sub(r"\\bibinfo\{[^}]+\}\{([^{}]*)\}", r"\1", item)
        item = plain(item).replace("{", "").replace("}", "")
        out.append(f"[{number}] " + re.sub(r"\s+", " ", item).strip())
    markdown = "\n\n".join(out) + "\n"
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    if re.search(r"\\(?:begin|end|textbf|shortstack|chapter|section|cite|ref)\b", markdown):
        raise RuntimeError("Unconverted LaTeX in Markdown companion")
    (THESIS / "THESIS.md").write_text(markdown, encoding="utf-8")


def main():
    FIGURES.mkdir(exist_ok=True)
    (THESIS / "figures").mkdir(exist_ok=True)
    print("Generating thesis figures from retained evidence", flush=True)
    make_figures()
    compile_pdf()
    markdown_companion()
    print("Built thesis PDF and synchronized Markdown companion", flush=True)


if __name__ == "__main__":
    main()
