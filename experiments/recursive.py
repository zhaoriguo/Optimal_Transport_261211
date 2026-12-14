"""Paired rule updates. No Hessian is passed to the learners."""
import argparse
from excursions import np, excursions, write, Path
from scipy.stats import t as student

D, N, R = 12, 6, .25
STAGES = (1,1,1,2,2,2,4,4)
REPS, SEED, CAP = 500, 792103, 5000
I = np.eye(D)
EPS = 1.e-4


def sym(x):
    return (x+x.swapaxes(-1,-2))/2


def inverse(A):
    v,Q = np.linalg.eigh(A)
    return (Q/np.maximum(v,.5)[:,None,:])@Q.swapaxes(-1,-2)


def improve(D0, estimate):
    proposal = sym(2*D0-D0@estimate@D0)
    spectrum = np.linalg.eigvalsh(proposal)
    bad = (spectrum[:,0]<=0) | (spectrum[:,-1]>2.)
    proposal[bad] = D0[bad]
    return proposal, bad


def evaluate(A,eigen):
    root=np.sqrt(eigen)
    rho=np.max(np.abs(np.linalg.eigvalsh(I-A*root[:,None]*root[None,:])),axis=-1)
    k=np.full(len(A),CAP)
    ok = rho<1.
    k[ok]=np.minimum(CAP,np.maximum(1,np.ceil(np.log(EPS)/np.log(np.maximum(rho[ok],1.e-20))))).astype(int)
    hit = ok.copy()
    hit[ok] = (k[ok]*np.log(np.maximum(rho[ok],1.e-20))<=np.log(EPS)+1e-10)
    return rho,k,hit


def pivot_cutoff():
    # The rank of another independent continuous pivot is uniform on 1,...,10000.
    z=np.random.default_rng(625191).standard_normal((9999,D,D))
    pivots=np.max(np.abs(np.linalg.eigvalsh(sym(z))),axis=1)
    return np.sort(pivots)[9875-1]


def certificate(D0,A,info,sigma,cutoff):
    # Simultaneous 90% net bound over all eight prescribed prefixes.
    a=2*sigma*np.sqrt(2*(D*np.log(9.)+np.log(2*len(STAGES)/.1))/info)
    vals,Q=np.linalg.eigh(D0)
    assert vals.min()>0
    root=(Q*np.sqrt(vals)[:,None,:])@Q.swapaxes(-1,-2)
    score=np.max(np.abs(np.linalg.eigvalsh(sym(I-root@A@root))),axis=1)
    extra=vals[:,-1]*cutoff*sigma/np.sqrt(info)
    return (np.maximum(0.,score-a*vals[:,-1]),score+a*vals[:,-1],
            np.maximum(0.,score-extra),score+extra)


def run(kappa,sigma,cutoff):
    rng=np.random.default_rng([SEED,kappa])
    eig=np.geomspace(1.,kappa,D)
    H=np.diag(eig)
    b=rng.normal(size=D)
    scalar=np.broadcast_to(2*I/(1+kappa),(REPS,D,D)).copy()
    current=scalar.copy()
    stale=scalar.copy()
    info=0.
    total=0.
    elapsed=0
    rejected=np.zeros(REPS,dtype=int)
    rejected0=rejected.copy()
    V=np.linalg.qr(np.random.default_rng(9901).normal(size=(D,D)))[0]
    rows=[]
    for j,h in enumerate(STAGES,1):
        x=excursions(N,D,h,R).reshape(-1,D)
        t=len(x)//N
        elapsed+=t
        v=(x.T@x)[0,0]
        # All learners see exactly the same data. A past-dependent orientation
        # changes the locations while preserving the scalar scatter.
        U=np.linalg.eigh(current)[1]
        loc=x@U.swapaxes(-1,-2)
        assert np.allclose(loc.swapaxes(-1,-2)@loc,v*I)
        assert np.allclose(loc.mean(1),0.)
        obs=loc@H+b+sigma*rng.normal(size=loc.shape)
        total=total+sym(obs.swapaxes(-1,-2)@loc)
        info+=v
        A=total/info
        if j==1:
            first=A.copy()
        current,bad=improve(current,A)
        stale,bad0=improve(stale,first)
        rejected+=bad
        rejected0+=bad0
        alt=scalar.copy()
        for _ in range(j):
            alt,_=improve(alt,A)
        # A diagonal baseline learns on the same coordinate system as the data.
        diagonal=I/np.maximum(np.diagonal(A,axis1=1,axis2=2)[:,None,:],.5)
        # A second coordinate frame tests the structural advantage of diagonality.
        rotated=V.T@A@V
        dense=V@(I/np.maximum(np.diagonal(rotated,axis1=1,axis2=2)[:,None,:],.5))@V.T
        for label,matrix in (("feedback",current),("stale",stale),("replay",alt),("inverse",inverse(A)),("diagonal",diagonal),("rotated_diagonal",dense)):
            rho,k,hit=evaluate(matrix,eig)
            lower,upper,lb,ub=certificate(matrix,A,info,sigma,cutoff)
            marks=rejected if label=="feedback" else rejected0 if label=="stale" else np.zeros(REPS,dtype=int)
            for u in range(REPS):
                rows.append(dict(kappa=kappa,sigma=sigma,epoch=j,T=elapsed,policy=label,rep=u,
                                 rho=rho[u],lower=lower[u],upper=upper[u],pivot_lb=lb[u],pivot_ub=ub[u],steps=k[u],hit=int(hit[u]),rejections=marks[u],
                                 rounds=elapsed+k[u],calls=N*elapsed+k[u]))
    return rows


def main(dest):
    dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    cutoff=pivot_cutoff()
    for k in [4,16,64,256]:
        for s in [.04,.16]:
            rows.extend(run(k,s,cutoff))
    # Save an unrounded paired table and compressed trial archive with numerical arrays.
    cols={n:np.array([u[n] for u in rows]) for n in rows[0]}
    np.savez_compressed(dest/"trials.npz",**cols)
    summary=[]
    for k in [4,16,64,256]:
        for s in [.04,.16]:
            for epoch in range(1,len(STAGES)+1):
                family=(cols["sigma"]==s)&(cols["kappa"]==k)&(cols["epoch"]==epoch)
                ref=family & (cols["policy"]=="feedback")
                for policy in ["feedback","stale","replay","inverse","diagonal","rotated_diagonal"]:
                    mask=family & (cols["policy"]==policy)
                    assert np.array_equal(cols["rep"][mask],np.arange(REPS))
                    T=cols["T"][mask][0]
                    rho=cols["rho"][mask]
                    steps=cols["steps"][mask]
                    diff=steps-cols["steps"][ref]
                    half=student.ppf(.975,REPS-1)*np.std(diff,ddof=1)/np.sqrt(REPS)
                    scalar=int(np.ceil(np.log(EPS)/np.log((k-1)/(k+1))))
                    cheb=int(np.ceil(np.arccosh(1/EPS)/np.arccosh((k+1)/(k-1))))
                    summary.append(dict(kappa=k,sigma=s,epoch=epoch,T=T,policy=policy,median=np.median(rho),
                        p90=np.quantile(rho,.90),
                        cert_strong=sum(cols["upper"][mask]<=.1),cert_contract=sum(cols["upper"][mask]<1.),
                        cert_median=np.median(cols["upper"][mask]),
                        pivot_cutoff=cutoff,pivot_strong=sum(cols["pivot_ub"][mask]<=.1),
                        pivot_contract=sum(cols["pivot_ub"][mask]<1.),
                        pivot_median=np.median(cols["pivot_ub"][mask]),
                        pivot_misses=sum((cols["pivot_lb"][mask]>rho)|(cols["pivot_ub"][mask]<rho)),
                        uncovered=sum((cols["lower"][mask]>rho)|(cols["upper"][mask]<rho)),contract=sum(rho<1),strong=sum(rho<=.1),hits=sum(cols["hit"][mask]),
                        mean_steps=steps.mean(),mean_rounds=T+steps.mean(),median_steps=np.median(steps),
                        paired=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half,
                        any_rejection=sum(cols["rejections"][mask]>0),scalar=scalar,chebyshev=cheb))
    write(dest/"summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
