# Minimax Limits of Self-Improvement under Imperfect Verification and Bounded Exploration

Zhaori Guo and Gennaro Auricchio

[Manuscript PDF](preprint/MinimaxLimits.pdf) · [Empirical supplement PDF](preprint/ExplorationSupplement.pdf) · [Experiment code and data tables](experiments/README.md)

The manuscript studies the verification ceiling, learning a metric from gradients, and the cost of bounded exploration. Section 11 reports the digits noise diagnostic and Covertype R6. The empirical supplement gives the exact risk calculation for paired rays, the endpoint controls and the full R6 protocol.

## Build

The manuscript and supplement are independent LaTeX documents. Run from this directory with the included JMLR style and BibTeX.

```sh
latexmk -pdf main.tex
latexmk -pdf supplement.tex
```

Alternatively, run `tectonic main.tex` and `tectonic supplement.tex`. The PDFs under `preprint/` are compiled snapshots. In Overleaf, choose `main.tex` for the paper or `supplement.tex` for the companion document.

The [reproduction guide](experiments/README.md) covers the two additional studies. No raw data or local caches are distributed.
