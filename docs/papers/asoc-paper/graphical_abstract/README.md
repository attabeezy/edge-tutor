# Graphical abstract

`graphical_abstract.pdf` is the submission file (vector);
`graphical_abstract.png` is 1880 px wide (requirement: >= 1328 px,
landscape, readable at 13 cm). `placeholder.png` is superseded; it is kept
only for layout testing and must not be submitted.

## Triptych (left to right)

1. **System**: offline flow (textbook chunks, Arctic embeddings, question +
   history, top-5 support decision, 4-bit Qwen3.5-0.8B, QLoRA teaching,
   tutor reply + one question) with the reconciled memory figures.
2. **Evidence decision**: supported [0.6022, 0.7425] vs unsupported
   [0.4865, 0.6666] bands, overlap 0.6022-0.6666, both operating points
   (0.6022: 10/10 + 8/10; 0.6759: 6/10 + 0/10).
3. **Adaptation**: base vs adapted bars (all-checks 8/24 -> 18/24;
   one-question 8/24 -> 20/24).

All artwork is original (matplotlib, project palette) or directly derived
from the bundled measurements: no generative-AI imagery, no third-party
material, no primary-data manipulation. Regenerate with
`python <temp>/make_grabs.py` (script kept outside the repo; rerun from
the archived spec above if needed).
