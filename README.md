# Minimax Hessian Estimation under Transport Constraints

Zhaori Guo and Gennaro Auricchio

[Manuscript](preprint/MinimaxHessianEstimation.pdf) · [Online Appendix 1](preprint/OnlineAppendix1.pdf) · [Replication guide](experiments/README.md)

## Question

How many sequential rounds of parallel noisy gradients are required to estimate a full Hessian when positions must be reached by moving a population? The lower bound applies to adaptive policies under a total squared Wasserstein movement budget. A fixed design meets the same order with individual step limits and closed paths.

## Reading guide

| Section | Result | Source |
|---|---|---|
| 3 | Observation model, transport budgets and minimax round complexity | [Model](sec/setup.tex) |
| 4 | Symmetric regression, exact Gaussian law and fixed-design minimax risk | [Estimation](sec/fixed.tex) |
| 5 | Balanced excursions and the ring spectrum | [Designs](sec/design.tex) |
| 6 | Occupation measures, posterior lower bound and fixed-horizon risk | [Lower bound](sec/lower.tex) |
| 7 | Frozen preconditioning, return cost and evaluator discrepancy | [Deployment](sec/deploy.tex) |
| 8 | Gaussian, quadratic, handwritten digits and Covertype comparisons | [Experiments](sec/experiments.tex) |

The minimax target is full-matrix identification. The deployment bound applies to a specified two-stage procedure. Its second stage uses full gradients after the metric has been frozen. The empirical objectives test noisy estimation and cost accounting on fixed populations.

## Build

The manuscript and online appendix compile independently from the repository root with the included JMLR style. Their figures are bundled. The main document contains the proofs.

```sh
tectonic main.tex
tectonic supplement.tex
```

Alternatively run pdfLaTeX, BibTeX, and two more pdfLaTeX passes on main, and two pdfLaTeX passes on supplement. Author disclosures must be confirmed before submission.

The preceding broad manuscript and experimental supplement are preserved at commit `33a23b124fa67420cceba58ab36acbab8e96132a`.
