"""Post-hoc sensitivity analysis for the illustrative (d,n,T)=(8,4,28) cell."""
from few_agents import dataset,path,write_table
import numpy as np
from pathlib import Path
import argparse

def main(out,seed=20261215, reps=300, count=20):
    x,y=dataset()
    n,T,d,b,r,lam=4,28,8,32,.1,.5
    H=x.T@x/len(x)+lam*np.eye(d)
    ans=[]
    for j in range(count):
        rot,batchseed=np.random.SeedSequence([seed,j]).spawn(2)
        Q,R=np.linalg.qr(np.random.default_rng(rot).normal(size=(d,d)))
        Q=Q*np.sign(np.diag(R))
        assert np.allclose(Q.T@Q,np.eye(d))
        stat=dict(rotation=j, seed=seed, reps=reps)
        for kind in ("arc","ring"):
            rng=np.random.default_rng(batchseed)
            pos=path(n,d,T,r,kind)@Q
            cx=pos-pos.mean(0)
            v,U=np.linalg.eigh(cx.T@cx)
            hits=0
            for start in range(0,reps,50):
                m=min(reps-start,50)
                idx=rng.integers(0,len(x),(m,n*T,b))
                data=x[idx]
                res=np.einsum("mibj,ij->mib",data,pos)-y[idx]
                q=np.einsum("mib,mibj->mij",res,data)/b+lam*pos
                z=(q@U).swapaxes(-1,-2)@(cx@U)
                err=U@((z+z.swapaxes(-1,-2))/(v[:,None]+v[None,:]))@U.T-H
                hits+=int((np.max(np.abs(np.linalg.eigvalsh(err)),axis=-1)<=lam/4).sum())
            stat[kind]=hits/reps
        stat["delta"]=stat["arc"]-stat["ring"]
        ans.append(stat)
    write_table(out/"rotations.csv",ans)
    for key in ["arc","ring","delta"]:
        vals=np.array([o[key] for o in ans])
        print(key, vals.mean(),vals.min(),vals.max(),vals.std(ddof=1))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("sensitivity"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    main(a.out)
