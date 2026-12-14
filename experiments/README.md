# Bounded exploration experiments

This directory accompanies the [empirical supplement](../preprint/ExplorationSupplement.pdf). The first experiment isolates a noise mechanism on a fixed quadratic. The second measures the number of rounds and sample evaluations on a nonquadratic empirical objective.

## Reproduction

Run the following commands from the repository root with Python 3.10. The reference runs used Python 3.10.0 and the package versions in [requirements.txt](requirements.txt). The commands write to new directories under `replay/`. Use a fresh path for another run. Covertype is fetched by scikit-learn on first use. The raw datasets are not included.

```sh
python -m pip install -r experiments/requirements.txt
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
| [r2_local_runs.csv](r2_local_runs.csv) | Existing local R2-prime observations used to correct the earlier table, separate from R6 |

The grid uses replicate IDs 0–39. The follow-up uses 10000–10199. Each seed combines the master seed, population, horizon and replicate. Rotations and data draws are shared across methods for each paired comparison. Results are conditional on one objective and starting direction. The nominal intervals describe Monte Carlo variation, with no correction for choosing a setting after the grid. The grid and follow-up are summarised separately. The same draws recur across some settings, so pooling all rows as independent replicates would be inappropriate.

- `fixed`, `diagonal` and `oracle` start immediately. The last has access to the solution Hessian. The diagonal baseline uses the PCA variances. All three use the same movement constraint.
- `pooled` and `last` share all 20-agent queries. Their fits use either all rounds or just the last one. `arc` and `ring` have free and closed endpoints respectively. `arc_return` spends part of the original horizon on the return and collects gradients throughout.
- `arc_then_back` reuses the complete arc fit, then walks back in five extra rounds without gradient calls. The endpoint displacement column records the position before these extra steps. The reported peak update is measured during exploitation. The code checks exploration and return lengths independently.
- One preselected worker continues from its deployment point using a full gradient at every update. The fit is frozen. `raw_seed_error` is measured before clipping and shrinkage. `rounds` includes exploration, any extra return, and optimisation up to the cap of 200. A missed target has `hit=0`. One gradient is one call irrespective of batch size. Sample counts charge every batch element and all 16,384 examples per full gradient. Costs exclude common preprocessing, diagnostic evaluations, oracle construction and linear algebra.
- The protocol tests check path feasibility, identifiability on exact affine gradients, trust-region optimality conditions, and replay of selected stored trials. The report validates sample counts, update budgets, pairing and stopping rules.
