"""Interleaved local exploration with an imperfect, fixed Covertype verifier."""
from excursions import ROOT, Path, sys, np, write
import argparse
import json
from scipy.special import expit
from scipy.stats import t
sys.path.insert(0,str(ROOT/"r6"))
from run import world, plans, query, fit, REG, I, D

BATCH, N, T, EPOCHS, STEPS, R = 1024,5,8,6,4,.1
REPS, SEED = 60, 810547
POLICIES = ("feedback","freeze","direct","scalar","bfgs")


def grad(X,y,w):
    return X.T@(expit(X@w)-y)/len(y)+REG*w


def hess(X,w):
    p=expit(X@w)
    return (X.T*(p*(1-p)))@X/len(X)+REG*I


def optimum(X,y):
    w=np.zeros(D)
    for _ in range(40):
        g=grad(X,y,w)
        if np.linalg.norm(g)<1.e-12:
            return w
        w-=np.linalg.solve(hess(X,w),g)
    raise ValueError("Newton solver")


def clamp(A,a,b):
    e,U=np.linalg.eigh((A+A.T)*.5)
    return (U*np.clip(e,a,b))@U.T


def run(W,rep,size):
    data,labels,truth=W[:3]
    idx=np.random.default_rng([SEED,rep]).permutation(len(data))[:size]
    X,y=data[idx],labels[idx]
    target=optimum(X,y)
    L=np.linalg.eigvalsh(hess(X,np.zeros(D)))[-1]
    ring=plans(N,T,R)["ring"].reshape(-1,D)
    rows=[]
    for label in POLICIES:
        probe=label in ("feedback","direct","freeze")
        prev=None
        inv=I/L
        w=np.zeros(D)
        first=None
        for j in range(1,EPOCHS+1):
            old=inv.copy()
            if probe:
                rot,draw=np.random.SeedSequence([SEED,rep,j,size]).spawn(2)
                Q=np.linalg.qr(np.random.default_rng(rot).normal(size=(D,D)))[0]
                loc=w+ring@Q
                assert np.allclose(loc[T-1::T],w)
                A=clamp(fit(loc,query(X,y,loc,BATCH,np.random.default_rng(draw))),REG,L)
                if j==1:
                    first=clamp(2*inv-inv@A@inv,1/L,1/REG)
                if label=="feedback":
                    inv=clamp(2*inv-inv@A@inv,1/L,1/REG)
                elif label=="direct":
                    inv=np.linalg.inv(A)
                else:
                    inv=first
            for _ in range(STEPS if probe else STEPS+T):
                g=grad(X,y,w)
                if label=="bfgs":
                    if prev is not None:
                        s=w-prev[0]
                        v=g-prev[1]
                        if s@v>1.e-18:
                            Z=I-np.outer(s,v)/(s@v)
                            inv=clamp(Z@inv@Z.T+np.outer(s,s)/(s@v),1/L,1/REG)
                    prev=(w.copy(),g.copy())
                step=-(2./3 if probe else 1.)*inv@g
                step*=min(1.,R/max(1.e-30,np.linalg.norm(step)))
                assert np.linalg.norm(step)<R+1.e-10
                w=w+step
            nf=j*(STEPS if probe else STEPS+T)
            nb=j*N*T if probe else 0
            rows.append(dict(size=size,rep=rep,policy=label,epoch=j,rounds=j*(T+STEPS),
                      calls=nf+nb,examples=size*nf+BATCH*nb,
                      gap=np.linalg.norm(truth-target),verifier=np.linalg.norm(w-target),
                      latent=np.linalg.norm(w-truth),change=np.linalg.norm(inv-old,2)))
    return rows


def report(rows):
    out=[]
    for size in (1024,8192):
        for j in range(1,EPOCHS+1):
            group=[q for q in rows if q["size"]==size and q["epoch"]==j]
            for label in POLICIES:
                sel=[q for q in group if q["policy"]==label]
                ref=[q for q in group if q["policy"]=="feedback"]
                assert [q["rep"] for q in sel]==[q["rep"] for q in ref]==list(range(REPS))
                info={k:sel[0][k] for k in ("size","epoch","policy","rounds","calls","examples")}
                for metric in ("gap","verifier","latent","change"):
                    a=np.array([q[metric] for q in sel])
                    diff=a-np.array([q[metric] for q in ref])
                    half=t.ppf(.975,len(a)-1)*np.std(diff,ddof=1)/np.sqrt(len(a))
                    info.update({metric:a.mean(),metric+"_diff":diff.mean(),
                                 metric+"_lo":diff.mean()-half,metric+"_hi":diff.mean()+half})
                out.append(info)
    return out


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--out",type=Path,required=True)
    dest=arg.parse_args().out
    dest.mkdir(parents=True,exist_ok=False)
    W=world()
    assert W[-1]["data_id_sha256"]==json.loads((ROOT/"r6/results/settings.json").read_text())["data_id_sha256"]
    rows=[q for size in (1024,8192) for rep in range(REPS) for q in run(W,rep,size)]
    write(dest/"interleaved.csv",rows)
    write(dest/"interleaved_summary.csv",report(rows))
