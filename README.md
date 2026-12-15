# Recursive Self-Improvement under Imperfect Verification and Transport Constraints

Zhaori Guo and Gennaro Auricchio

[Manuscript](preprint/RSI_OT_JMLR.pdf) · [Online Appendix 1](preprint/RSI_OT_Online_Appendix.pdf) · [Replication guide](experiments/README.md) · [中文修订说明](REVISION_zh.md)

## Research question

How much exploration does it take to learn a rule that transfers across directions, and how much of the gain reaches the latent target? In RSI-OT the same matrix updates solutions and corrects its own residual. A uniform guarantee across local quadratic tasks requires learning inverse curvature. The feasible paths of the workers determine the cost of that learning.

The paper separates the worst-case uncertainty in a target from the distance observed on a particular data set. On Covertype at round 72, continued revision improved the distance to the verifier optimum in all 60 paired runs at each subset size. It improved the distance to the full-data optimum in 25 of 60 runs with 1,024 verifier rows and 49 of 60 with 8,192. Section 10.3 and Online Appendix 1 give the paired comparison and the squared-distance decomposition.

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

The transfer test uses a fixed function of the current gradient with a symmetric derivative at zero. Training may adapt to all past observations. With a fixed fit, the self-update is a Newton–Schulz iteration. The experiments compare repeated updates, restarts and direct inversion on the same data. The interleaved logistic experiment also includes BFGS, which uses deployment history.

## Build

Compile the two documents independently from the repository root. The JMLR style, bibliography and figures are included.

```sh
tectonic main.tex
tectonic supplement.tex
```

The manuscript has 50 pages including Appendices A and B and the references. The 10-page online appendix contains the experimental protocols and additional results. The [archived-data checks](experiments/check_rsi.py) reproduce the paired contrasts and verify numerical examples from the analysis.

## Earlier versions

The broader manuscript is preserved at commit 33a23b124fa67420cceba58ab36acbab8e96132a. The compact estimation paper is retained on jmlr-focus at c83ea1518aae18990ba30a459aacbaac50d1a23b. The follow-up archive is on archive/ot-followups-33a23b1. These historical versions are separate from this draft.
