"""Check the archived RSI-OT results and independent consequences of the model."""
from excursions import np, ROOT
from scipy.stats import t
import csv
from pathlib import Path
import argparse


def records(f):
    with f.open(newline="") as src:
        return list(csv.DictReader(src))


def check_scatter():
    for n in (1,2,5):
        for T in (1,2,7,16):
            N=n*T
            D=np.eye(T)-np.eye(T,k=-1)
            L=np.kron(np.eye(n),D.T@D)
            v=L@np.ones(N)
            A=L-np.outer(v,v)/v.sum()
            w=np.linalg.eigvalsh(A)
            a=4*np.sin(np.pi*(2*np.arange(T)+1)/(4*T+2))**2
            b=4*np.sin(np.pi*np.arange(1,T)/(2*T))**2
            assert np.allclose(w,np.sort(np.r_[0,np.tile(a,n-1),b]))
    rng=np.random.default_rng(5711)
    for d in (2,5,12):
        X=rng.normal(size=(d,d))
        G=np.eye(d)+X@X.T
        v,Q=np.linalg.eigh(G)
        root=(Q*np.sqrt(v))@Q.T
        inv=(Q/np.sqrt(v))@Q.T
        D=2*np.eye(d)/(v[-1]+v[0])
        A=rng.normal(size=(d,d))
        A=G+.005*(A+A.T)
        R=np.eye(d)-root@D@root
        new=2*D-D@A@D
        H=root@D@root
        assert np.allclose(np.eye(d)-root@new@root,R@R+H@inv@(A-G)@inv@H)
        mu=np.linalg.norm(R,2)
        for k in (1,2,5):
            assert np.isclose(np.linalg.norm(np.linalg.matrix_power(R,k),2),mu**k)


def close(row,key,val):
    assert np.isclose(float(row[key]),val,rtol=1e-10,atol=1e-12),(key,row[key],val)


def check_distance_bounds():
    """Check the proximal equality example, a norm bound and the tilt identity."""
    rng = np.random.default_rng(20261215)
    for _ in range(100):
        lam, delta, tau, x0 = np.exp(rng.uniform(-2, 2, size=4))
        q = 1 / (1 + lam * tau)
        x = x0
        for step in range(1, 16):
            x = (x + tau * delta) / (1 + lam * tau)
            assert np.isclose(x, q**step * x0 + (1 - q**step) * delta / lam)

        # Pointwise steps with bounded perturbations in one dimension.
        old = np.sort(rng.normal(size=8))
        target = np.sort(rng.normal(size=8))
        bias = rng.uniform(-delta, delta, size=8)
        new = (old + tau * (lam * target - bias)) * q
        def rms(u):
            return np.sqrt(np.mean(u**2))
        assert rms(new - target) <= q * rms(old - target) + (1 - q) * delta / lam + 1e-12

        # A tilt opposite the scaled residual attains the dual-ball bound.
        a = rng.normal(size=(4, 4))
        g = a @ a.T + lam * np.eye(4)
        r = rng.normal(size=4)
        radius = delta / np.sqrt(np.linalg.eigvalsh(g)[-1])
        norm = np.sqrt(r @ g @ r)
        h = -radius * (g @ r) / norm
        assert np.linalg.norm(h) <= delta + 1e-12
        shifted = r - np.linalg.solve(g, h)
        assert np.isclose(np.sqrt(shifted @ g @ shifted), norm + radius)


def check_quadratic(dest):
    with np.load(dest/"trials.npz",allow_pickle=False) as src:
        a={k:src[k] for k in src.files}
    assert len(a["T"])==192000
    assert np.array_equal(a["calls"],6*a["T"]+a["steps"])
    assert np.array_equal(a["rounds"],a["T"]+a["steps"])
    hit=(a["rho"]<1)&(a["steps"]*np.log(np.maximum(a["rho"],1.e-20))<=np.log(1.e-4)+1.e-10)
    assert np.array_equal(a["hit"],hit)
    assert np.all((a["steps"]==5000)|hit)
    summary=records(dest/"summary.csv")
    assert len(summary)==384
    category=np.unique(a["policy"],return_inverse=True)[1]
    policies=np.unique(a["policy"]).tolist()
    key=((a["kappa"]*100+np.rint(a["sigma"]*100).astype(int))*10+a["epoch"])*10+category
    used=set()
    for row in summary:
        k=int(row['kappa'])
        epoch=int(row['epoch'])
        base=((k*100+round(float(row['sigma'])*100))*10+epoch)*10
        mark=base+policies.index(row['policy'])
        assert mark not in used
        used.add(mark)
        i=key==mark
        f=key==base+policies.index("feedback")
        assert np.array_equal(a['rep'][i],np.arange(500))
        assert set(a["T"][i])=={int(row["T"])}
        r=a["rho"][i]
        cost=a["steps"][i]
        for name,val in (("median",np.median(r)),("p90",np.quantile(r,.9)),
              ("contract",sum(r<1)),("strong",sum(r<=.1)),("mean_steps",np.mean(cost)),
              ("hits",a["hit"][i].sum()),("any_rejection",sum(a["rejections"][i]>0)),
              ("scalar",np.ceil(np.log(1e-4)/np.log((k-1)/(k+1)))),
              ("chebyshev",np.ceil(np.arccosh(1e4)/np.arccosh((k+1)/(k-1))))):
            close(row,name,val)
        for hi,lo,tag,miss in (("upper","lower","cert","uncovered"),
                               ("pivot_ub","pivot_lb","pivot","pivot_misses")):
            up=a[hi][i]
            close(row,tag+"_strong",sum(up<=.1))
            close(row,tag+"_contract",sum(up<1))
            close(row,tag+"_median",np.median(up))
            close(row,miss,sum((up<r)|(a[lo][i]>r)))
        diff=cost-a["steps"][f]
        half=t.ppf(.975,499)*np.std(diff,ddof=1)/np.sqrt(500)
        for name,val in [("paired",diff.mean()),("lo",diff.mean()-half),("hi",diff.mean()+half)]:
            close(row,name,val)
    for k,mean in [(4,104),(16,104),(64,125.824)]:
        i=(a['policy']=='feedback')&(a['sigma']==.04)&(a['kappa']==k)
        passed=a["pivot_ub"][i].reshape(8,500)<=.1
        assert passed.any(0).all()
        rounds=a["T"][i].reshape(8,500)[passed.argmax(0),np.arange(500)]
        assert np.isclose(rounds.mean(),mean)
        if k == 16:
            assert np.all(rounds == 104)
            success = a["rho"][i].reshape(8, 500) <= .1
            assert not success[:4].any() and success[4].sum() == 496


def check_interleave(dest):
    records_all=records(dest/"interleaved.csv")
    summaries=records(dest/"interleaved_summary.csv")
    assert len(records_all)==3600 and len(summaries)==60
    data={}
    for u in records_all:
        group=(int(u["size"]),int(u["epoch"]),u["policy"])
        size,j,policy=group
        probe=policy in ("feedback","freeze","direct")
        close(u,"rounds",j*12)
        close(u,"calls",j*(44 if probe else 12))
        close(u,"examples",j*(40*1024+4*size if probe else 12*size))
        assert abs(float(u["latent"])-float(u["verifier"]))<=float(u["gap"])+1e-10
        data.setdefault(group,[]).append(u)
    for row in summaries:
        size,j,policy=int(row["size"]),int(row["epoch"]),row["policy"]
        group=data[size,j,policy]
        ref=data[size,j,"feedback"]
        assert [int(v["rep"]) for v in group]==list(range(60))
        for metric in ("gap","latent","verifier","change"):
            v=np.array([float(u[metric]) for u in group])
            diff=v-np.array([float(u[metric]) for u in ref])
            close(row,metric,v.mean())
            close(row,metric+"_diff",diff.mean())
            h=t.ppf(.975,59)*np.std(diff,ddof=1)/np.sqrt(60)
            close(row,metric+"_lo",diff.mean()-h)
            close(row,metric+"_hi",diff.mean()+h)
            if policy=="freeze" and j==1:
                assert np.allclose(diff,0)
            if policy=="freeze" and j==6 and metric=="latent":
                assert diff.mean()+h<0 if size==1024 else diff.mean()-h>0
    check_target_gains(data)


def check_target_gains(data):
    """Recompute the round-72 contrasts and squared errors from paired distances."""
    paired = {}
    for size, wins, components in [
        (1024, 25, [0.002791, -0.006392, -0.003601]),
        (8192, 49, [0.001412, -0.000581, 0.000832]),
    ]:
        def distances(policy):
            rows = data[size, 6, policy]
            assert [int(row["rep"]) for row in rows] == list(range(60))
            return np.array([[float(row[key]) for row in rows]
                             for key in ("verifier", "gap", "latent")])

        v0, gap0, t0 = distances("freeze")
        v1, gap1, t1 = distances("feedback")
        assert np.array_equal(gap0, gap1)
        assert np.all(v0 > v1)
        paired[size] = t0 - t1
        assert np.count_nonzero(paired[size] > 0) == wins
        cross0 = t0**2 - v0**2 - gap0**2
        cross1 = t1**2 - v1**2 - gap1**2
        assert np.all(np.abs(cross0) <= 2 * v0 * gap0 + 1e-12)
        assert np.all(np.abs(cross1) <= 2 * v1 * gap1 + 1e-12)
        terms = np.array([v0**2 - v1**2, cross0 - cross1, t0**2 - t1**2])
        assert np.allclose(terms[0] + terms[1], terms[2])
        assert np.array_equal(terms.mean(axis=1).round(6), components)
    gain = paired[8192] - paired[1024]
    mean = gain.mean()
    half = t.ppf(.975, 59) * gain.std(ddof=1) / np.sqrt(60)
    contrast = np.array([mean, mean - half, mean + half]).round(5)
    assert np.array_equal(contrast, [0.01775, 0.01257, 0.02294])
    print("Round 72: paired change in target gain and 95% interval", contrast)


def check_resolution(dest):
    rows=records(dest/"resolution.csv")
    assert len(rows)==280
    for ds,ref in [("covertype",[-.498,-1.029]),("california",[-.372,-.816])]:
        group=[r for r in rows if r["dataset"]==ds]
        sizes=sorted({int(u["n"]) for u in group})
        for metric,target in zip(("gap","excess"),ref):
            obs=[[float(u[metric]) for u in group if int(u["n"])==s] for s in sizes]
            assert all(len(v)==20 for v in obs)
            slope=np.polyfit(np.log(sizes),np.log(np.mean(obs,axis=1)),1)[0]
            assert round(slope,3)==target


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"rsi")
    d=parser.parse_args().data
    check_scatter()
    check_distance_bounds()
    check_quadratic(d)
    check_interleave(d)
    check_resolution(d)
    print("Passed: action frequencies, residual identity, 192000 rule evaluations, 3600 interleaved records and 280 verifier fits.")
