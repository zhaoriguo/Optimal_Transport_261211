# RSI-OT experiments

This directory accompanies the [paper](../preprint/RSI_OT_JMLR.pdf) and [Online Appendix 1](../preprint/RSI_OT_Online_Appendix.pdf). The five figure PDFs are bundled. All numerical inputs for inspecting the main results are included.

## Reproduction

Run the following commands from the repository root with Python 3.10. The reference runs used Python 3.10.0 and the package versions in [requirements.txt](requirements.txt). The commands write to new directories under `replay/`. Use a fresh path for another run. Covertype is fetched by scikit-learn on first use. The raw datasets are not included.

```sh
python -m pip install -r experiments/requirements.txt
python experiments/recursive.py --out replay/rules
python experiments/interleave.py --out replay/interleaved
python experiments/resolution.py --out replay/resolution
python experiments/rsi_figures.py --out replay/figures
python experiments/check_rsi.py

python experiments/gaussian.py --out replay/gaussian
python experiments/quadratic.py --out replay/quadratic
python experiments/excursions.py --out replay/excursions
python experiments/check_tables.py --closed replay/excursions --out replay/combined.csv

python experiments/digits/check_ridge.py --out replay/rays
python experiments/digits/few_agents.py --out replay/paths
python experiments/digits/rotate.py --out replay/rotations
python experiments/digits/audit.py --out replay/digits_audit
python experiments/digits/figure.py --out replay/digits_figures

python experiments/r6/run.py --workers 4 --out replay/r6
python experiments/r6/run.py --workers 4 --followup --out replay/r6/followup
python experiments/r6/report.py --input replay/r6 --out replay/report
python experiments/r6/test_protocol.py -v
```

For a small Covertype check run `python experiments/r6/run.py --workers 2 --smoke --out replay/smoke`. The report needs both complete R6 runs. To regenerate the R6 figure and tables directly from the stored trials, run `python experiments/r6/report.py --out replay/from_archive`. The digits figure reads the archived `digits/reference` and `digits/checks` CSVs. The audit recomputes all 66 original minibatch design cells and compares them with the archived reference. Numerical libraries may change the last few digits.

## RSI-OT results

- [Rule updates](recursive.py) simulate the sequential probe blocks and six policies. [Trial arrays](rsi/trials.npz) can be read with NumPy using allow_pickle=False. [Summary](rsi/summary.csv) has 384 rows including paired contrasts, rejection counts, exact worst-direction scores and two observable certificates. The independent order-statistic cutoff is generated once with a separate seed.
- [Interleaved updates](interleave.py) use the R6 loader and fit on fixed, nested verifiers. The loader checks the row-index hash in r6/results/settings.json. [Raw records](rsi/interleaved.csv) and [paired summaries](rsi/interleaved_summary.csv) cover six cycles, two sizes, five policies and 60 permutations. The random indices are drawn from the actual verifier size. All original R6 inputs still use the full sample.
- [Verifier resolution](resolution.py) repeats the earlier R1 fit comparison with the same sampling stream, including the intermediate draws between populations. [All 280 fits](rsi/resolution.csv) are included. This script also uses the California housing data fetched through scikit-learn.
- [Figure generation](rsi_figures.py) reads the bundled RSI summaries by default. [Checks](check_rsi.py) use the bundled results and require no dataset download. To inspect a fresh replay, collect the files generated in replay/rules, replay/interleaved and replay/resolution under a new common folder, then pass that folder via --data to the checks and figure script. The separate output paths keep runs from overwriting each other.
- The spectral tests check the action frequencies against direct diagonalisation, the update residual identity and the symmetric matrix power formula. Trial checks recompute means, paired intervals, coverage counts, costs and verifier-size slopes. At round 72 they also compare verifier sizes within permutations, count improvements on each target, and recover the cross term from the three recorded distances before averaging. The script checks numerical examples of equality in the proximal distance bound and the dual-norm tilt identity.

## Theory and deployment checks

- [Gaussian grid](closed/grid.csv) and [geometry](closed/geometry.csv) regenerate with `gaussian.py`. The program verifies feasibility and scatter for balanced excursions, checks regression covariances on 5,000 independent draws and evaluates the exact Gaussian error law on 2,000 draws per setting. Its figure is `paths.pdf`. The two reference curves use the measured 90% threshold at 24 workers to set their common scale.
- [Quadratic trials](closed/quadratic.csv) and [summaries](closed/quadratic_summary.csv) use the actual symmetric fit and trust-region update on 32 cells with 500 trials each. The matrix criterion and the deployment target are separate fields. Failures contribute 5,000 updates. No failure is omitted. The program checks the theoretical deployment bound for successful matrix estimates. Identifiers pair the same Gaussian draws within a horizon. The diagonal quadratic has a fixed weakest starting direction.
- [Closed excursions on Covertype](closed/excursions.csv) add 400 observations at the previously selected setting. The program reuses the R6 generator, sample hash, QR rotations, replicate identifiers and cost convention. The data were generated after examining the original paired comparison. [Combined summary](closed/combined.csv) includes every method and deterministic control at this setting.
- To check the Covertype tables without downloading data or running the optimiser, use `python experiments/check_tables.py --out combined_check.csv` with a fresh destination. The program validates pairing and accounting in the archived grid, follow-up and excursion trials. It reports the paid-return contrast and its pointwise paired interval. With fresh outputs, pass both `--base replay/r6` and `--closed replay/excursions` after running the R6 commands.
- The original R6 figure and summaries use the original grid and four follow-up policies. The two extra excursion cells are tabulated separately in the combined file. The scripts write new files only. Figure files for rebuilding the PDFs are `paths.pdf`, `digits_diagnostic.pdf` and `r6_budget.pdf`.

## Handwritten digits

The data come from [Alpaydin and Kaynak, Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We use the scikit-learn subset, convert labels to parity, centre and project the features onto the top eight principal components and normalise their mean squared norm.

- [Rays](digits/reference/measurements.csv) and [slopes](digits/reference/summary.csv) use 1,000 replicates. Slopes fit five horizons from 64 to 256. The exact second-moment formula concerns squared Frobenius error. Operator-norm slopes are descriptive. The frozen control uses the true Hessian.
- [Path grid](digits/reference/few_agents.csv) and [random rotations](digits/reference/rotations.csv) compare free arcs and rings. The [zero-query baseline](digits/checks/baseline.json) already meets the original tolerance on this instance.
- [Endpoint checks](digits/checks/grid.csv) compare the two paths with a shorter arc that returns inside the budget. [Fresh draws](digits/checks/fresh.csv) use seed 47291. The two tolerances share trials. Paired differences are design minus ring. Standard errors use trial-level differences in the hit indicators.

## R6 on Covertype

We use [Blackard, Covertype (1998)](https://doi.org/10.24432/C50K5N) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), restricted to classes 1 and 2. The 16,384-row draw, centring, scaling and PCA are fixed across methods. Sample selection and version information appear in [settings.json](r6/results/settings.json). Cold and warm starts share the same sample. These are optimisation experiments with no held-out accuracy endpoint.

| File | Contents |
|---|---|
| [trials.csv](r6/results/trials.csv) | 296 stochastic cells with 40 trials each and 12 deterministic controls |
| [paired.csv](r6/results/followup/paired.csv) | 200 fresh replicates at each start for each of four policies, after selecting a grid cell |
| [summary.csv](r6/results/summary.csv) | Means including failures, success counts, sample costs, median excess objective and errors |
| [paired_effects.csv](r6/results/paired_effects.csv) | Within-replicate contrasts and pointwise 95% Student intervals |

The grid uses replicate IDs 0–39. The follow-up uses 10000–10199. Each seed combines the master seed, population, horizon and replicate. Rotations and data draws are shared across methods for each paired comparison. Results are conditional on one objective and starting direction. The nominal intervals describe Monte Carlo variation, with no correction for choosing a setting after the grid. The grid and follow-up are summarised separately. The same draws recur across some settings, so pooling all rows as independent replicates would be inappropriate.

- `fixed`, `diagonal` and `oracle` start immediately. The last has access to the solution Hessian. The diagonal baseline uses the PCA variances. All three use the same movement constraint.
- `pooled` and `last` share all 20-agent queries. Their fits use either all rounds or just the last one. `arc` and `ring` have free and closed endpoints respectively. `arc_return` spends part of the original horizon on the return and collects gradients throughout.
- `arc_then_back` reuses the complete arc fit, then walks back in five extra rounds without gradient calls. The endpoint displacement column records the position before these extra steps. The reported peak update is measured during exploitation. The code checks exploration and return lengths independently.
- One preselected worker continues from its deployment point using a full gradient at every update. The fit is frozen. `raw_seed_error` is measured before clipping and shrinkage. `rounds` includes exploration, any extra return, and optimisation up to the cap of 200. A missed target has `hit=0`. One gradient is one call irrespective of batch size. Sample counts charge every batch element and all 16,384 examples per full gradient. Costs exclude common preprocessing, diagnostic evaluations, oracle construction and linear algebra.
- The protocol tests check path feasibility, identifiability on exact affine gradients, trust-region optimality conditions, and replay of selected stored trials. The report validates sample counts, update budgets, pairing and stopping rules.
