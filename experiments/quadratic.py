"""Direct noisy exploration and exact-gradient deployment on fixed quadratics."""
from excursions import ROOT, excursions, np, sys, write, Path
import argparse
sys.path.insert(0,str(ROOT/"r6"))
from run import steps, fit, plans

D, N, R, NOISE, REPS, SEED = 10, 5, .1, .03, 500, 87261
EPS = 1e-5
START = np.zeros(D)
START[0] = R


def evaluate(H, points, noise, T):
    # Exploration is centred at the origin. The minimiser is -START.
    observed = (points + START)@H + noise
    A = np.stack([fit(points, response) for response in observed])
    errors = np.linalg.norm(A-H,ord=2,axis=(1,2))
    good = errors <= .25
    P = 1.5*A
    fallback = np.linalg.eigvalsh(A)[:,0] <= 0
    P[fallback] = H[-1,-1]*np.eye(D)
    eig, U = np.linalg.eigh(P)
    x = np.tile(START, (REPS,1))
    k = np.zeros(REPS,dtype=int)
    for _ in range(5000):
        ix = np.flatnonzero(np.linalg.norm(x,axis=1)>EPS)
        if not len(ix):
            break
        grad = x[ix]@H
        v = steps(grad,eig[ix],U[ix],R)
        assert np.linalg.norm(v,axis=1).max() <= R+1e-10
        x[ix] += v
        k[ix] += 1
    hit = np.linalg.norm(x,axis=1)<=EPS
    assert hit[good].all() and (k[~hit]==5000).all()
    bound = int(np.ceil(2*np.log(15*R/(7*EPS))/np.log(15/8)))
    assert (k[good]<=bound).all()
    return errors,k,fallback,hit


def run(out):
    # The rotation is independent of the spectra and common across all cells.
    Q,_ = np.linalg.qr(np.random.default_rng(SEED).normal(size=(D,D)))
    records, summary = [],[]
    for T in (8,16,32,64):
        noise = np.random.default_rng([SEED,T]).normal(0,NOISE,(REPS,N*T,D))
        for name,p in [("excursion",excursions(N,D,T//8,R)),("ring",plans(N,T,R)["ring"])]:
            assert np.allclose(p[:,-1,:],0)
            points = p.reshape(-1,D)@Q
            for cond in (9,16,64,256):
                H = np.diag(np.geomspace(1,cond,D))
                fixed = int(np.ceil(np.log(R/EPS)/(-np.log1p(-1/cond))))
                error,k,fallback,hit = evaluate(H,points,noise,T)
                spec = dict(T=T,design=name,kappa=cond,fixed=fixed)
                for j in range(REPS):
                    records.append(dict(**spec,rep=j,error=error[j],fallback=int(fallback[j]),
                                        target=int(hit[j]),updates=k[j],rounds=k[j]+T,calls=N*T+k[j]))
                summary.append(dict(**spec,accurate=int(np.sum(error<=.25)),hits=int(sum(hit)),mean_error=error.mean(),
                                    fallback=int(sum(fallback)),rounds=T+k.mean(),
                                    se=k.std(ddof=1)/np.sqrt(REPS),calls=N*T+k.mean()))
    write(out/"quadratic.csv",records)
    write(out/"quadratic_summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    run(args.out)
