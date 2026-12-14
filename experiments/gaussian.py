"""Finite-horizon study of closed paths under the exact Gaussian law."""
import argparse
from excursions import ROOT, excursions, np, sys, write, Path
sys.path.insert(0, str(ROOT/"digits"))
from audit import paths, make_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, R, NOISE, TOL, SEED = 24, 1., 2., .25, 41703
REPS = 2000


def normals(d):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, d]))
    z = np.triu(rng.standard_normal((REPS, d, d)))
    return z + np.swapaxes(np.triu(z, 1), -2, -1)


def errors(z, eigenvalues):
    a = eigenvalues
    variance = 1./(a[None,:]+a[:,None])
    np.fill_diagonal(variance, 1./a)
    return np.max(abs(np.linalg.eigvalsh(z*np.sqrt(variance))), axis=1)


def check():
    for d in (2,3,7,10,15):
        for n in (1,2,5,15,42):
            for h in (1,2,6):
                x = excursions(n,d,h,.2).reshape(-1,d)
                k = (d+n-1)//n
                v = np.linalg.eigvalsh(x.T@x)
                assert min(v) >= n*(4*h*k)**3*.2**2/(96*d*k**2) - 1e-10
                make_fit(x,np.diag(1+np.arange(d)))
    # One set of full regressions checks the covariance used in the simulations.
    x = paths(5,10,16)[0][0]
    U = np.linalg.eigh(np.cov(x.T, bias=True)*len(x))[1]
    v = np.linalg.eigvalsh(np.cov(x.T, bias=True)*len(x))
    rng = np.random.default_rng(86452)
    H = np.diag(np.arange(1.,11.))
    fitted = make_fit(x,H)(x@H+3+rng.normal(size=(5000,len(x),10)))
    delta = U.T@(fitted-H)@U
    expected = 1/(v[:,None]+v[None,:])
    np.fill_diagonal(expected,1/v)
    assert np.max(abs(np.var(delta,axis=0)/expected-1)) < .10


def main(out):
    check()
    z = normals(D)
    unit = errors(z, np.ones(D))
    rows = []
    for n in (1,2,3,4,6,12,24,48,96,192,384):
        k = (D+n-1)//n
        energy = (D**2*NOISE**2/(n*TOL**2*R**2))**(1/3)
        # For these divisibility choices the excursion scatter is isotropic.
        for h in range(1,33):
            p = excursions(n,D,h,R).reshape(-1,D)
            a = (p.T@p)[0,0]
            assert np.allclose(p.T@p, a*np.eye(D))
            err = NOISE*unit/np.sqrt(a)
            rows.append(dict(n=n,h=h,T=4*k*h,energy=energy,scale=energy*k**(2/3),
                             gamma=a,success=(err<=TOL).mean(),q90=np.quantile(err,.90),
                             mean=err.mean(),se=err.std(ddof=1)/np.sqrt(REPS)))
    write(out/"grid.csv",rows)
    first = [next(v for v in rows if v["n"]==n and v["success"]>=.9)
             for n in sorted({v["n"] for v in rows})]
    print([(v["n"],v["T"],round(v["T"]/v["scale"],3)) for v in first])
    # Compare geometry at the Covertype horizon under identical Gaussian errors.
    z = normals(10)
    designs = paths(5,10,16)[0]+[excursions(5,10,2,.1).reshape(-1,10)]
    controls = []
    for name,x in zip(("arc","ring","arc_return","excursion"),designs):
        xc = x-x.mean(0)
        a = np.linalg.eigvalsh(xc.T@xc)
        err = errors(z,a)
        controls.append(dict(design=name,min_eig=a[0],root_trace=np.sqrt((1/a).sum()),
                             mean=err.mean(),se=err.std(ddof=1)/np.sqrt(REPS)))
    print(controls)
    write(out/"geometry.csv",controls)
    plt.rcParams.update({"font.size":9.2,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig, (ax,bx) = plt.subplots(1,2,figsize=(5.9,2.8),layout="constrained",
                                gridspec_kw={"width_ratios":[1.06,1]})
    blue,teal,red="#214C78","#008376","#B14E22"
    ns = np.array([v["n"] for v in first])
    ax.loglog(ns,[v["T"] for v in first],"o-",c=blue,label="90% success",ms=5)
    scales = np.array([v["scale"] for v in first])
    energy = np.array([v["energy"] for v in first])
    factor = next(v["T"]/v["scale"] for v in first if v["n"]==D)
    ax.plot(ns,factor*scales,ls="--",color=teal,label="With turning")
    ax.plot(ns,factor*energy,ls=":",color=red,label="Energy alone",lw=2)
    ax.set_xticks([1,4,12,24,96,384],["1","4","12","24","96","384"])
    ax.set_yticks([20,50,100,200,500,1000],["20","50","100","200","500","1000"])
    ax.minorticks_off()
    ax.set(xlabel="Workers",ylabel="Exploration rounds")
    ax.legend(frameon=False,fontsize=9,loc="upper right",borderaxespad=.05,handlelength=1.2,labelspacing=.2,handletextpad=.3)
    ax.set_title("(a)  Excursions, d = 24",loc="left",fontsize=10)
    for j in (0,1,3):
        p = np.vstack((np.zeros(2),designs[j][:16,:2]))
        bx.plot(*p.T,".-",color=[blue,teal,None,red][j],ms=4,lw=1.3,
                label=["Arc","Ring",None,"Excursion"][j])
    bx.scatter([0],[0],s=26,color="black",zorder=6)
    bx.set_aspect("equal", anchor="N")
    bx.set(xlabel="Coordinate 1",ylabel="Coordinate 2", xlim=(-.64,.74),ylim=(-.42,.84))
    bx.set_xticks([-.5,0,.5])
    bx.set_yticks([-.4,-.2,0,.2,.4,.6,.8])
    bx.set_title("(b)  One worker, T = 16",loc="left",fontsize=10)
    bx.legend(frameon=False,fontsize=9,loc="upper left",borderaxespad=.0,handlelength=1,labelspacing=.15,handletextpad=.3)
    for a in (ax,bx):
        a.spines[["top","right"]].set_visible(False)
        a.grid(True,lw=.5,color="#dce2e8")
        a.set_axisbelow(True)
    fig.savefig(out/"paths.pdf",metadata={"CreationDate":None})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    main(args.out)
