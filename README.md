# Depth Buys Rate, Not the Ceiling

An optimal-transport theory of recursive self-improvement under imperfect verification (IEEE Transactions format, IEEEtran journal class).

- `main.tex`: main paper (sections in `sec/`)
- `supplementary.tex`: notation, proofs and experimental details (in `app/`)
- `preamble.tex`, `macros.tex`: shared packages, theorem environments and notation
- `references.bib`, `figures/`

Build: `latexmk -pdf main.tex` (the bundled `latexmkrc` compiles `supplementary.tex` first, so cross-references between the two documents resolve through `xr-hyper`).
