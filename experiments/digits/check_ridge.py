"""Supplementary ridge study for bounded exploration, independent of the author's code.
Python 3.10+, NumPy and scikit-learn. All outputs are written to a new results folder.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits

def dataset(d=8):
    x, y = load_digits(return_X_y=True)
    x = x - x.mean(0)
    _, v = np.linalg.eigh(x.T @ x)
    v = v[:, ::-1][:, :d]
    v = v * np.sign(v[np.argmax(abs(v), axis=0), np.arange(d)])
    x = x @ v
    x /= np.sqrt((x*x).sum(1).mean())
    return np.ascontiguousarray(x), np.where(y % 2 == 0, 1., -1.)

def wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    den = 1 + z*z / n
    mid = (p + z*z/(2*n)) / den
    delta = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return mid-delta, mid+delta

def write_table(fname, rows):
    with fname.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def simulate(out, reps=1000, seed=20261213):
    x,y = dataset()
    N,d=x.shape
    n, b, r, lam = 2*d,32,0.1,0.5
    # We estimate H for the entire fixed empirical distribution. No test-set claim.
    H=x.T@x/N+lam*np.eye(d)
    a=-y[:,None]*x
    mean_a=a.mean(0)
    def moment(z,k):
        v=z.var(axis=0, ddof=0)
        return (v.sum()+v[k])/(4*b)
    A=sum(moment(a,k) for k in range(d))
    B=sum(moment(x*x[:,k,None],k) for k in range(d))
    sigma2=a.var(0).mean()/b
    assert np.isclose(A, d*(d+1)*sigma2/4)
    meta=dict(reps=reps, seed=seed, n=n, d=d, N=N, batch=b, radius=r, lam=lam, sigma=np.sqrt(sigma2),
              eig_H=np.linalg.eigvalsh(H).tolist(),A=A,B=B, python=sys.version.split()[0],
              numpy=np.__version__,sklearn=sklearn.__version__)
    print(json.dumps(meta),flush=True)
    (out/"settings.json").write_text(json.dumps(meta,indent=2), encoding="utf-8")
    times=[1,2,4,8,12,16,20,24,28,32,40,48,64,96,128,192,256]
    rng1,rng2=[np.random.default_rng(z) for z in np.random.SeedSequence(seed).spawn(2)]
    S={k:np.zeros((reps,d,d)) for k in ('gaussian','minibatch','frozen')}
    # Pairs (+t*r e_k,-t*r e_k) in each round. Column k is indexed by the second axis.
    # Store the transposed estimates before symmetrization.
    axes=np.eye(d)
    q2=q4=0
    results=[]
    for t in range(1,max(times)+1):
        s=t*r
        q2 += t**2
        q4 += t**4
        # Independent with-replacement batches for each replicate, sign, column and time.
        idx=rng1.integers(0,N,size=(2,reps,d,b))
        draws=x[idx]
        signs=np.array([1.,-1.])[:,None,None,None]
        pred=signs*s*np.einsum("sikbj,kj->sikb",draws,axes,optimize=False)
        g=np.einsum("sikb,sikbj->sikj",pred-y[idx],draws,optimize=False)/b
        g+=signs*lam*s*axes
        frozen=np.einsum("sikb,sikbj->sikj",-y[idx],draws,optimize=False)/b+signs*s*H.T
        gaussian=mean_a+signs*s*H.T+np.sqrt(sigma2)*rng2.normal(size=(2,reps,d,d))
        if t==1:
            exact=mean_a+signs*s*H.T
            assert np.allclose((exact[0]-exact[1])/(2*s),H.T)
            # Check one simulated column against a direct gradient calculation.
            assert np.allclose(g[0,0,2],draws[0,0,2].T@(draws[0,0,2]@(s*axes[2])-y[idx[0,0,2]])/b+lam*s*axes[2])
        for name,data in [('gaussian',gaussian),('minibatch',g),('frozen',frozen)]:
            raw=(data[0]-data[1])/(2*s)
            sym=(raw+raw.transpose(0,2,1))/2
            S[name]+=t**2*sym
            if t not in times:continue
            for rule,estimate in [('last',sym),('pooled',S[name]/q2)]:
                err=estimate-H
                eig=np.linalg.eigvalsh(err)
                op=np.maximum(abs(eig[:,0]),abs(eig[:,-1]))
                hits=int((op<=lam/4).sum())
                lo,hi=wilson(hits,reps)
                nf2=(err*err).sum((1,2))
                numer_B=B if name=='minibatch' else 0.
                exact=A/(r*r*q2)+numer_B*q4/q2**2 if rule=='pooled' else A/(r*r*t*t)+numer_B
                results.append(dict(T=t,n_queries=t*n,noise=name,estimate=rule,success=hits/reps,
                                    wilson_low=lo,wilson_high=hi,mean_op=op.mean(),
                                    op_se=op.std(ddof=1)/np.sqrt(reps),rms_fro=np.sqrt(nf2.mean()),
                                    predicted_rms_fro=np.sqrt(exact),mse_ratio=nf2.mean()/exact))
        if t in [16,64,128,256]:print("round",t,flush=True)
    write_table(out/"measurements.csv",results)
    slopes=[]
    for name in S:
        for rule in ('last','pooled'):
            rows=[z for z in results if z['noise']==name and z['estimate']==rule]
            tail=[z for z in rows if z['T']>=64]
            def slope(col):
                return np.polyfit(np.log([z['T'] for z in tail]),np.log([z[col] for z in tail]),1)[0]
            row=dict(noise=name,estimate=rule,op_slope=slope("mean_op"),fro_slope=slope("rms_fro"),
                     predicted_fro_slope=slope("predicted_rms_fro"),
                     first_grid_T_ge_90pct=next((z["T"] for z in rows if z["success"]>=.9),None))
            slopes.append(row)
            print(row,flush=True)
    write_table(out/"summary.csv",slopes)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--reps",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=20261213)
    args=parser.parse_args()
    if args.reps<2:parser.error("Use at least 2 replicates.")
    args.out.mkdir(parents=True,exist_ok=False)
    simulate(args.out,args.reps,args.seed)
