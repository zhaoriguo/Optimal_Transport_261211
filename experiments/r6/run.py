"""R6. Bounded exploration followed by deployment of one designated worker."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import sklearn
from scipy.special import expit
from sklearn.datasets import fetch_covtype

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "digits"))
from audit import paths as small_paths, R as path_unit

N, D, REG, CAP, EPS = 16384, 10, .03, 200, 1e-4
SEED = 6202417
HORIZONS = {1: (16, 32, 64, 128), 5: (4, 8, 16, 32, 64), 20: (4, 8, 16, 32, 64)}
RADII, BATCHES = (.05, .10), (128, 2048)
TAU = 2/3
I = np.eye(D)


def world():
    X, labels = fetch_covtype(return_X_y=True)
    ids = np.flatnonzero((labels == 1) | (labels == 2))
    assert len(ids) == 495141
    use = np.random.default_rng(SEED).choice(ids, N, replace=False)
    Z = X[use]
    y = (labels[use] == 2).astype(float)
    Z -= Z.mean(0)
    dev = Z.std(0)
    Z /= np.where(dev == 0, 1., dev)
    _, U = np.linalg.eigh(Z.T @ Z / N)
    V = U[:, ::-1][:, :D-1]
    V = V * np.sign(V[abs(V).argmax(0), np.arange(D-1)])
    X = np.column_stack((Z @ V, np.ones(N)))
    def hess(w):
        p = expit(X @ w)
        return (X.T * (p*(1-p))) @ X / N + REG*I
    w = np.zeros(D)
    for _ in range(50):
        g = X.T @ (expit(X @ w) - y) / N + REG*w
        if np.linalg.norm(g) < 1e-12:
            break
        w -= np.linalg.solve(hess(w), g)
    assert np.linalg.norm(g) < 1e-12
    H = hess(w)
    H0 = hess(np.zeros(D))
    assert np.max(np.abs(H0 - np.diag(H0.diagonal()))) < 1e-11
    L = np.linalg.eigvalsh(H0)[-1]
    unit = np.random.default_rng(SEED+1).normal(size=D)
    starts = {"cold": np.zeros(D), "warm": w + .01*unit/np.linalg.norm(unit)}
    meta = dict(N=N, d=D, reg=REG, max_total_rounds=CAP, epsilon=EPS, seed=SEED,
                n_class2=int(y.sum()), data_id_sha256=hashlib.sha256(use.astype("<i8").tobytes()).hexdigest(),
                hstar_eigenvalues=np.linalg.eigvalsh(H).tolist(), L=L,
                distance_cold=np.linalg.norm(w), optimal_loss=float(loss(X,y,w[None])[0]),
                python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                scipy=scipy.__version__)
    return X, y, w, H, H0, L, starts, meta


def loss(X, y, P):
    z = X @ P.T
    return np.mean(np.logaddexp(0., z)-y[:, None]*z, axis=0) + .5*REG*np.sum(P*P, axis=1)


def steps(G, val, U, r):
    """Solve the Euclidean trust-region quadratic using its scalar dual variable."""
    q = np.einsum("bij,bi->bj", U, G)
    step = -q/val
    ix = np.flatnonzero(np.sum(step*step, axis=1) > r*r)
    if len(ix):
        g, v = q[ix], val[ix]
        lo = np.zeros((len(ix), 1))
        hi = np.linalg.norm(g, axis=1, keepdims=True)/r
        for _ in range(35):
            mid = (lo+hi)/2
            too_far = np.sum((g/(v+mid))**2, axis=1, keepdims=True) > r*r
            lo = np.where(too_far, mid, lo)
            hi = np.where(too_far, hi, mid)
        step[ix] = -g/(v+hi)
    return np.einsum("bij,bj->bi", U, step)


def deploy(W, x0, P, metric_over_tau, r, T):
    X, y, w, H = W[:4]
    def norm(A):
        return np.sqrt(np.sum((A @ H)*A, axis=-1))
    initial = norm(x0-w)
    P = P.copy()
    val, U = np.linalg.eigh(metric_over_tau)
    assert val.min() > 0
    k = np.zeros(len(P), dtype=int)
    peak = np.zeros(len(P))
    for _ in range(CAP-T):
        ix = np.flatnonzero(norm(P-w) > EPS*initial)
        if not len(ix):
            break
        A = P[ix]
        grad = (X.T @ (expit(X @ A.T) - y[:,None])).T / N + REG*A
        s = steps(grad, val[ix], U[ix], r)
        peak[ix] = np.maximum(peak[ix], np.linalg.norm(s, axis=1))
        P[ix] += s
        k[ix] += 1
    rel = norm(P-w)/initial
    assert np.all(np.isfinite(rel)) and peak.max() <= r+1e-9
    assert np.all((rel <= EPS) | (k+T == CAP))
    return k, rel, loss(X, y, P)-W[-1]["optimal_loss"], peak


def plans(n, T, r):
    if n == 2*D:
        rays = np.vstack((I,-I))[:,None,:] * (r*np.arange(1,T+1))[None,:,None]
        return {"pooled":rays}
    designs, _, _ = small_paths(n,D,T)
    return {k:p.reshape(n,T,D)*(r/path_unit)
            for k,p in zip(("arc", "ring", "arc_return"), designs)}


def query(X, y, P, b, rng):
    ans = np.empty_like(P)
    for a in range(0, len(P), 64):
        positions = P[a:a+64]
        idx = rng.integers(0, len(X), size=(len(positions), b))
        Z = X[idx]
        residual = expit((Z @ positions[:,:,None])[:,:,0]) - y[idx]
        ans[a:a+64] = (residual[:,None,:] @ Z)[:,0,:] / b + REG*positions
    return ans


def fit(positions, gradients):
    z = positions-positions.mean(0)
    val, U = np.linalg.eigh(z.T @ z)
    assert val.min() > 1e-12
    m = (gradients @ U).T @ (z @ U)
    return U @ ((m+m.T)/(val[:,None]+val[None,:])) @ U.T


def one_cell(W, spec, *, offset=0, return_control=False):
    start, r, b, n, T, reps = spec
    X, y, w, H, H0, L, starts, meta = W
    x0 = starts[start]
    p = expit(X @ x0)
    Hseed = (X.T * (p*(1-p))) @ X / N + REG*I
    methods = {}
    if T == 0:
        # No noisy oracle calls. The diagonal is already known from PCA eigenvalues.
        for name, M in (("fixed", L*I), ("diagonal", np.diag(H0.diagonal())), ("oracle", H/TAU)):
            methods[name] = [(x0, M, None, 0.)]
    else:
        for name, plan in plans(n,T,r).items():
            assert np.max(np.linalg.norm(np.diff(plan,axis=1,prepend=np.zeros((n,1,D))),axis=2)) <= r+1e-10
            for j in range(reps):
                # Couple orientations and draws across methods at a given horizon.
                ss = np.random.SeedSequence([SEED, n, T, j + offset])
                rot, draws = ss.spawn(2)
                Q, B = np.linalg.qr(np.random.default_rng(rot).normal(size=(D,D)))
                Q *= np.sign(np.diag(B))
                points = x0 + plan.reshape(-1,D) @ Q
                g = query(X,y,points,b,np.random.default_rng(draws))
                for variant in (("pooled","last") if name == "pooled" else (name,)):
                    sl = slice(T-1,None,T) if variant == "last" else slice(None)
                    A = fit(points[sl],g[sl])
                    val, U = np.linalg.eigh(A)
                    # Shrink by 10% toward the scalar bound, after eigenvalue clipping.
                    M = .9*((U*np.clip(val,REG,L)) @ U.T) + .1*L*I
                    err = np.linalg.norm(A-Hseed,2)
                    # Deploy agent 0, fixed before any observation, from its true endpoint.
                    methods.setdefault(variant,[]).append((points[T-1],M/TAU,err,np.linalg.norm(points[T-1]-x0)))
    if return_control:
        # Same fitted matrices and queries as "arc". Pay for a straight walk back.
        methods["arc_then_back"] = methods["arc"]
    rows = []
    for name, fits in methods.items():
        P, M, errs, distances = zip(*fits)
        P = np.array(P)
        extra = 0
        if name == "arc_then_back":
            extra = int(np.ceil(max(distances)/r-1e-10))
            move = (x0-P)/extra
            assert np.linalg.norm(move,axis=1).max() <= r+1e-10
            for _ in range(extra):
                P += move
            assert np.allclose(P,x0,atol=1e-12,rtol=0)
        k, rel, gap, peak = deploy(W,x0,P,np.array(M),r,T+extra)
        for j in range(len(fits)):
            rows.append(dict(start=start,r=r,b=b,n=n,T=T,method=name,rep=j+offset,
                             explore_queries=n*T,exploit_rounds=k[j],rounds=T+extra+k[j],
                             queries=n*T+k[j],examples=b*n*T+N*k[j],hit=int(rel[j]<=EPS),
                             relative_distance=rel[j],loss_gap=gap[j],peak_update=peak[j],
                             endpoint_displacement=distances[j],raw_seed_error=errs[j]))
    return rows


def task(group):
    W, grid = group
    return [row for spec in grid for row in one_cell(W,spec)]


def followup(group):
    W, start, offset = group
    return one_cell(W, (start,.10,128,5,16,20), offset=offset, return_control=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--followup", action="store_true", help="Run separate endpoint comparison")
    args = p.parse_args()
    tic = time.perf_counter()
    W = world()
    print(W[-1], flush=True)
    reps = 3 if args.smoke else args.reps
    args.out.mkdir(exist_ok=False,parents=True)
    if args.followup:
        if args.smoke:
            p.error("Choose either --smoke or --followup")
        jobs = [(W,s,j) for s in W[-2] for j in range(10000,10200,20)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = [row for chunk in pool.map(followup, jobs) for row in chunk]
        with (args.out/"paired.csv").open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        return
    grid = [(s,r,b,n,t,reps) for s in W[-2] for r in RADII for b in BATCHES
            for n,ts in HORIZONS.items() for t in ts if not args.smoke or (t==16 and b==128 and r==.10)]
    rows = [u for s in W[-2] for r in RADII for u in one_cell(W,(s,r,0,0,0,1))]
    print([(u["start"],u["r"],u["method"],u["rounds"]) for u in rows],flush=True)
    groups = [(W, grid[i:i+2]) for i in range(0,len(grid),2)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(task,groups)):
            rows.extend(result)
            print(f"Group {i+1}/{len(groups)} at {time.perf_counter()-tic:.1f} s",flush=True)
    with (args.out/"trials.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(W[-1],reps=reps,smoke=args.smoke,rows=len(rows))
    (args.out/"settings.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
