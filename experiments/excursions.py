"""Balanced, closed trajectories and a paired Covertype extension of R6."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def excursions(n, d, h, r):
    if min(n, d, h, r) <= 0:
        raise ValueError("n,d,h,r must be positive")
    k = (d+n-1)//n
    triangle = np.r_[np.arange(1,h+1), np.arange(h-1,-1,-1)]
    profile = np.r_[triangle, -triangle]*r
    axes = np.eye(d)[np.arange(n*k) % d].reshape(n, k, d)
    p = (axes[:, :, None, :] * profile[None, None, :, None]).reshape(n, 4*k*h, d)
    assert np.allclose(p.mean((0, 1)), 0) and np.all(p[:, -1] == 0)
    assert np.linalg.norm(np.diff(p, axis=1, prepend=np.zeros((n,1,d))),axis=-1).max() <= r+1e-10
    scatter = p.reshape(-1, d).T @ p.reshape(-1, d)
    expected = np.bincount(np.arange(n*k) % d)*r*r*(4*h**3+2*h)/3
    assert np.allclose(scatter, np.diag(expected))
    return p


def write(dest, rows):
    with dest.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def comparison(dest):
    sys.path.insert(0, str(ROOT/"r6"))
    import run
    world = run.world()
    meta = json.loads((ROOT/"r6/results/settings.json").read_text())
    assert world[-1]["data_id_sha256"] == meta["data_id_sha256"]
    assert np.allclose(world[-1]["hstar_eigenvalues"], meta["hstar_eigenvalues"])
    def plan(n, T, r):
        d = run.D
        k = (d+n-1)//n
        assert T % (4*k) == 0
        return {"excursion": excursions(n, d, T//(4*k), r)}
    previous = run.plans
    run.plans = plan
    rows = []
    try:
        for start in ["cold", "warm"]:
            for offset in range(10000,10200,20):
                rows.extend(run.one_cell(world, (start,.10,128,5,16,20),offset=offset))
            group = [v for v in rows if v["start"] == start]
            print(start, {k:np.mean([v[k] for v in group]) for k in
                          ("rounds", "queries", "examples", "hit", "raw_seed_error")}, flush=True)
    finally:
        run.plans = previous
    write(dest/"excursions.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    comparison(args.out)
