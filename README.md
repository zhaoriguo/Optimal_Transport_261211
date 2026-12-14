# Recursive Self-Improvement under Imperfect Verification and Transport Constraints

Zhaori Guo and Gennaro Auricchio

[Manuscript](preprint/RSI_OT_JMLR.pdf) · [Online Appendix 1](preprint/RSI_OT_Online_Appendix.pdf) · [Replication guide](experiments/README.md) · [中文修订说明](REVISION_zh.md)

## Research question

How much exploration does it take to learn a rule that improves every local direction, and how much of that gain can reach a latent task under imperfect verification? In RSI-OT an evolving matrix preconditions solution steps and updates itself using the residuals of a fitted model. We distinguish the cost of gathering new evidence from the cost of applying a known matrix iteration.

## Reading guide

| Sections | Question | Source |
| --- | --- | --- |
| 1–3 | Which part of the system changes, and what can it observe? | [Introduction](sec/intro.tex), [related work](sec/related.tex), [model](sec/population.tex) |
| 4–5 | What can an imperfect evaluator identify? Which rates can an improved rule change? | [Verification](sec/verification.tex), [geometry](sec/geometry.tex) |
| 6 | What information can a moving population gather? | [Oracle](sec/setup.tex), [estimator](sec/fixed.tex), [paths](sec/design.tex), [adaptive lower bound](sec/lower.tex) |
| 7 | How does the rule act on itself and when is new evidence required? | [Self-application](sec/recursive.tex) |
| 8 | When does performance force curvature learning? | [Theorem 10 and Corollary 5](sec/transfer.tex) |
| 9 | How much does the final query position matter? | [Deployment](sec/deploy.tex) |
| 10–12 | Do the benefits transfer to the target? | [RSI experiments](sec/feedback_experiments.tex), [diagnostics](sec/experiments.tex), [discussion](sec/discussion.tex) |
| A–B | What spectra are attainable and when is a rule safe to use locally? | [Action spectrum](app/spectrum.tex), [certificates](app/certify.tex) |

The uniform guarantee applies to a frozen, differentiable, memoryless response to the current gradient, with a symmetric derivative at zero. It permits arbitrary training procedures. The interleaved logistic experiment separately considers continued learning and an online BFGS control. The self-application formula is a Newton–Schulz update on a fitted matrix.

## Build

Compile the two documents independently from the repository root. The JMLR style, bibliography and figures are included.

```sh
tectonic main.tex
tectonic supplement.tex
```

The included PDFs have 50 and 10 pages. The first count includes the proofs in Appendices A and B and the references. The online appendix contains the protocols and additional results. Before submission, the authors should check the new proofs and claims, confirm author details, funding and conflicts, and consult the [JMLR author information](https://www.jmlr.org/author-info.html).

## Earlier versions

The broader manuscript is preserved at commit 33a23b124fa67420cceba58ab36acbab8e96132a. The compact estimation paper is retained on jmlr-focus at c83ea1518aae18990ba30a459aacbaac50d1a23b. The follow-up archive is on archive/ot-followups-33a23b1. These historical versions are separate from this draft.
