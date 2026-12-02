# `local/` assets: where they live and how to restore them

`local/` is git-ignored. On this machine it keeps only what the Android build
needs (`local/models/` and `local/MNN/`), plus `SOCRATIC_TUTOR_PLAN.md`
(kept local on purpose; also in git history before commit `bf48567`). Everything else is backed up or can
be fetched again from the sources below.

## Private backups

| What | Where |
|---|---|
| Tutor model, MNN export the app bundles (`local/models/Qwen3.5-0.8B-Tutor-MNN/`) | HF `attabeezy/edgetutor-qwen35-0.8b-tutor-mnn` |
| Tutor LoRA adapter + eval reports (`local/models/qwen35-tutor-v1/`) | HF `attabeezy/edgetutor-qwen35-tutor-v1-lora` |
| Teacher LoRA adapter + reports (`local/models/qwen35-teacher-v1/`) | HF `attabeezy/edgetutor-qwen35-teacher-v1-lora` |
| Demo videos, textbook excerpts, GES curricula, calculus index, thesis PDF | Kaggle `attabeezy/edge-tutor-local` (`edge-tutor-local.tar.xz`) |
| Thesis methodology `.tex` drafts and editing scripts (from `local/tmp/`) | Kaggle `attabeezy/edge-tutor-local` (`edge-tutor-thesis-drafts.tar.xz`, restores to `local/tmp_drafts/`) |

```powershell
hf download attabeezy/edgetutor-qwen35-0.8b-tutor-mnn --local-dir local/models/Qwen3.5-0.8B-Tutor-MNN
hf download attabeezy/edgetutor-qwen35-tutor-v1-lora --local-dir local/models/qwen35-tutor-v1
hf download attabeezy/edgetutor-qwen35-teacher-v1-lora --local-dir local/models/qwen35-teacher-v1
kaggle datasets download attabeezy/edge-tutor-local -p .
tar -xJf edge-tutor-local.tar.xz    # run at the repo root; restores local/data, local/output and both video folders
```

The Kaggle archive holds:

- `main videos/`: the four polished demos (calculus limits, chemistry balancing
  equations, physics motion, Python if-statements).
- `other videos/`: algebra/trig chat, controlled usage, calculus product rule,
  physics unit conversions, Python variables, and `edge_tutor_demo.mp4` (the
  derivatives walkthrough). Earlier derivatives takes were not kept.
- `data/raw/*.pdf`: the page excerpts used as tutor content (Biology,
  Chemistry, Physics, Mathematics, Python), cut from the books listed below.
- `data/raw/GES Curriculumn/`: six GES/NaCCA curriculum PDFs.
- `data/index/`: the *Calculus Made Easy* FAISS index and embeddings.
- `output/pdf/`: the built thesis PDF (`scripts/build_thesis.py` regenerates it).

## Public sources (not backed up; fetch again)

- **Base model** `local/models/Qwen3.5-0.8B-MNN/`:
  `hf download taobao-mnn/Qwen3.5-0.8B-MNN --local-dir local/models/Qwen3.5-0.8B-MNN`
- **Embedding model** `local/models/arctic.onnx` (+ `vocab.txt`): rebuilt from
  `Snowflake/snowflake-arctic-embed-xs` by `scripts/export_onnx.py`.
- **MNN source** `local/MNN/`: `git clone https://github.com/alibaba/MNN.git local/MNN`
  then `git -C local/MNN checkout 4a1ac982` (the commit in use; no local changes).
- **Full textbooks** the excerpts come from:
  - OpenStax *Biology 2e*: https://openstax.org/details/books/biology-2e
  - OpenStax *Chemistry 2e*: https://openstax.org/details/books/chemistry-2e
  - OpenStax *Physics* (high school): https://openstax.org/details/books/physics
  - OpenStax *Algebra and Trigonometry 2e*: https://openstax.org/details/books/algebra-and-trigonometry-2e
  - OpenStax *Introductory Statistics 2e*: https://openstax.org/details/books/introductory-statistics-2e
  - *Calculus Made Easy*, Silvanus Thompson (Project Gutenberg):
    https://www.gutenberg.org/ebooks/33283. `scripts/evaluate_calculus_routing.py`
    expects it at `local/data/raw/CalculusMadeEasy.pdf`.
  - Free High School Science Texts, *Maths* (2005): https://savannah.nongnu.org/projects/fhsst
  - Real Python, *Python Basics* (commercial; personal copy): https://realpython.com/products/python-basics-book/
- **GES curricula**: NaCCA, https://nacca.gov.gh (the copies are also in the Kaggle archive).
