"""Few-agent comparison on the same ridge problem. Run from the script folder."""
from check_ridge import dataset, wilson, write_table
from pathlib import Path
import argparse
import numpy as np


def path(n,d,T,r,kind):
    # Exactly one agent per coordinate block as 2*n divides d.
    h=d//(2*n)
    assert 2*h*n == d and T>2*h
    ell=np.arange(1,h+1)
    if kind=="arc":
        ang=(2*ell-.5)*np.pi
        rho=r*ell/np.linalg.norm(ell)/(2*np.sin(ang/(2*T)))
        sign=-1
    else:
        ang=2*ell*np.pi
        rho=r/(2*np.linalg.norm(np.sin(ang/(2*T))))
        sign=1
    freq=np.arange(1,T+1)[:,None]*ang/T
    block=np.stack([sign*(np.cos(freq)-1)*rho,np.sin(freq)*rho],axis=2).reshape(T,2*h)
    pos=np.zeros((n,T,d))
    for j in range(n):pos[j,:,2*h*j:2*h*(j+1)]=block
    assert np.allclose(np.linalg.norm(np.diff(pos,axis=1,prepend=np.zeros((n,1,d))),axis=-1),r)
    if kind=="ring":assert np.allclose(pos[:,-1,:],0)
    return pos.reshape(n*T,d)


def simulate(out,reps=1000,seed=20261214):
    x,y=dataset()
    N,d=x.shape
    lam=.5
    r=.1
    b=32
    a=-y[:,None]*x
    H=x.T@x/N+lam*np.eye(d)
    sigma=np.sqrt(a.var(0).mean()/b)
    rows=[]
    for n in (1,2,4):
        for budget in (64,80,88,96,104,112,128,160,192,256,320):
            T=budget//n
            for kind in ('arc','ring'):
                # Reuse draws across designs for each combination of n and budget.
                g1,g2=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,n,budget]).spawn(2)]
                pos=path(n,d,T,r,kind)
                cx=pos-pos.mean(0)
                v,U=np.linalg.eigh(cx.T@cx)
                assert v.min()>0
                D=cx@U
                def fit(q):
                    # Symmetric least squares with the intercept eliminated by centering.
                    cross=(q@U).swapaxes(-1,-2)@D
                    h=(cross+cross.swapaxes(-1,-2))/(v[:,None]+v[None,:])
                    return U@h@U.T
                full=pos@H.T+a.mean(0)
                assert np.allclose(fit(full),H)
                streams={'gaussian':[], 'minibatch':[]}
                for rep in range(0,reps,50):
                    m=min(reps-rep,50)
                    idx=g1.integers(0,N,(m,budget,b))
                    xx=x[idx]
                    residual=np.einsum("mibj,ij->mib",xx,pos)-y[idx]
                    batch=np.einsum("mib,mibj->mij",residual,xx)/b+lam*pos
                    noisy=full+sigma*g2.normal(size=(m,budget,d))
                    for key,query in [('gaussian',noisy),('minibatch',batch)]:
                        eig=np.linalg.eigvalsh(fit(query)-H)
                        streams[key].extend(np.max(abs(eig),axis=-1))
                for noise,val in streams.items():
                    hits=int((np.asarray(val)<=lam/4).sum())
                    lo,hi=wilson(hits,reps)
                    rows.append(dict(n=n,d=d,T=T,n_queries=budget,design=kind,noise=noise,
                        min_eig=v.min(),rms_radius=np.sqrt((pos**2).sum(1).mean()),
                        reps=reps,seed=seed,success=hits/reps,wilson_low=lo,wilson_high=hi,
                        mean_op=np.mean(val),op_se=np.std(val,ddof=1)/np.sqrt(reps)))
        print("n",n,flush=True)
    write_table(out/"few_agents.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("few"))
    p.add_argument("--reps",type=int,default=1000)
    p.add_argument("--seed",type=int,default=20261214)
    args=p.parse_args()
    if args.reps<2:p.error("Use at least 2 replicates.")
    args.out.mkdir(exist_ok=False,parents=True)
    simulate(args.out,args.reps,args.seed)
