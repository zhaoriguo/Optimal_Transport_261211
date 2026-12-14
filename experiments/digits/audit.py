"""Paired endpoint controls and a check on the success criterion in the digits pilot."""
from pathlib import Path
import csv
import json
import argparse

from few_agents import dataset, path, write_table
import numpy as np

B, R, LAM = 32, 0.1, 0.5
BUDGETS = (64, 80, 88, 96, 104, 112, 128, 160, 192, 256, 320)
NAMES = ("arc", "ring", "arc_return")


def paths(n, d, T):
    """Use the longest feasible prefix horizon m of a freshly designed m-round arc.
    Return in T-m equal steps. Every step, including the return, yields a query.
    """
    def arc_at(m):
        return path(n, d, m, R, "arc").reshape(n, m, d)

    def backtime(p):
        return int(np.ceil(np.linalg.norm(p[:, -1], axis=-1).max() / R - 1e-10))

    open_arc = arc_at(T)
    for m in range(T - 1, d // n, -1):
        a = arc_at(m)
        if backtime(a) <= T - m:
            break
    else:
        raise ValueError("No feasible arc followed by a straight return.")
    scale = np.arange(T - m - 1, -1, -1)[None, :, None] / (T - m)
    closed = np.concatenate((a, a[:, [-1], :] * scale), axis=1)
    ring = path(n, d, T, R, "ring").reshape(n, T, d)
    assert np.allclose(closed[:, -1], 0) and np.allclose(ring[:, -1], 0)
    designs = [open_arc, ring, closed]
    for p in designs:
        step = np.diff(p, axis=1, prepend=np.zeros((n, 1, d)))
        assert np.linalg.norm(step, axis=-1).max() <= R + 1e-9
    return [p.reshape(n * T, d) for p in designs], m, backtime(open_arc)


def make_fit(p, H):
    """Symmetric least squares with the intercept removed by centering the design."""
    z = p - p.mean(0)
    v, u = np.linalg.eigh(z.T @ z)
    assert v.min() > 0
    D = z @ u

    def fit(g):
        M = (g @ u).transpose(0, 2, 1) @ D
        return u @ ((M + M.transpose(0, 2, 1)) / (v[:, None] + v[None, :])) @ u.T

    # Full Hessian used only as an evaluation reference and a sanity check.
    assert np.allclose(fit((p @ H + 0.123)[None]), H)
    return fit


def run_cell(X, y, H, n, budget, seed, reps):
    assert budget % n == 0
    T, d = budget // n, X.shape[1]
    plans, m, extra = paths(n, d, T)
    fit = [make_fit(p, H) for p in plans]
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, budget]).spawn(2)[0])
    op = []
    for start in range(0, reps, 50):
        count = min(reps - start, 50)
        ii = rng.integers(0, len(X), size=(count, budget, B))
        xx = X[ii]
        errors = []
        for p, f in zip(plans, fit):
            residual = np.einsum("mibj,ij->mib", xx, p) - y[ii]
            grad = np.einsum("mib,mibj->mij", residual, xx) / B + LAM * p
            errors.append(np.max(np.abs(np.linalg.eigvalsh(f(grad) - H)), axis=1))
        op.append(np.stack(errors, axis=1))
    vals = np.concatenate(op)
    tags = dict(n=n, T=T, queries=budget, seed=seed, reps=reps,
                arc_return_outbound_rounds=m, arc_return_inbound_rounds=T-m,
                extra_rounds_to_return_after_full_arc=extra)
    rows = []
    for tol in (LAM / 4, LAM / 8):
        passed = (vals <= tol).astype(int)
        for j, design in enumerate(NAMES):
            diff = passed[:, j] - passed[:, 1]
            # Store discordant counts. Use paired differences for Monte Carlo uncertainty.
            delta = diff.mean()
            se = diff.std(ddof=1) / np.sqrt(reps)
            rows.append(dict(**tags, tolerance=tol, design=design,
                             mean_op=vals[:, j].mean(), op_se=vals[:, j].std(ddof=1)/np.sqrt(reps),
                             hits=passed[:, j].sum(), success=passed[:, j].mean(),
                             wins_vs_ring=(diff == 1).sum(), losses_vs_ring=(diff == -1).sum(),
                             delta_vs_ring=delta, paired_se=se))
    return rows


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    X, y = dataset()
    d = X.shape[1]
    H = X.T @ X / len(X) + LAM * np.eye(d)
    assert np.isclose(np.mean((X*X).sum(axis=1)), 1)
    base = (LAM + 1/d) * np.eye(d)
    base_error = float(np.linalg.norm(H - base, 2))
    meta = dict(N=len(y), d=d, batch=B, r=R, regularizer=LAM,
                condition=float(np.linalg.cond(H)), isotropic_scalar=LAM + 1/d,
                isotropic_error=base_error, pass_primary=bool(base_error <= LAM/4),
                pass_tighter=bool(base_error <= LAM/8))
    (out / "baseline.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta, flush=True)
    original = Path(__file__).resolve().parent / "reference" / "few_agents.csv"
    with original.open(encoding="utf-8", newline="") as f:
        ref = {(int(a["n"]), int(a["n_queries"]), a["design"]): a for a in csv.DictReader(f)
               if a["noise"] == "minibatch"}
    rows = []
    for n in (1, 2, 4):
        for budget in BUDGETS:
            cell = run_cell(X, y, H, n, budget, 20261214, 1000)
            for a in cell:
                if a["tolerance"] == LAM/4 and a["design"] != "arc_return":
                    old = ref[n, budget, a["design"]]
                    assert a["success"] == float(old["success"])
                    assert np.isclose(a["mean_op"], float(old["mean_op"]), atol=1e-10, rtol=0)
            rows.extend(cell)
        print("Reproduced original minibatch results for n =", n, flush=True)
    write_table(out / "grid.csv", rows)
    # Fresh Monte Carlo draws at two illustrative cells on the same dataset.
    fresh = []
    for budget in (112, 192):
        fresh.extend(run_cell(X, y, H, 4, budget, 47291, 5000))
    write_table(out / "fresh.csv", fresh)
    for a in fresh:
        print(a["T"], a["tolerance"], a["design"], a["success"],
              a["delta_vs_ring"], a["paired_se"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    main(parser.parse_args().out)
