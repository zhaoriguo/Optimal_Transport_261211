"""Verifier resolution experiment. Reproduce the original R1 sweep on fixed populations."""
import argparse
from excursions import np, Path, write

REG=1e-3


def _std(X):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    return (X - mu) / sd


def covertype_binary(classes=(1, 2)):
    """Covertype, two most frequent classes (spruce/fir vs lodgepole pine), standardised,
    with an intercept column appended. Returns X (N x 55), y in {0,1}."""
    from sklearn.datasets import fetch_covtype
    X, y = fetch_covtype(return_X_y=True)
    m = np.isin(y, classes); X, y = X[m].astype(float), (y[m] == classes[1]).astype(float)
    X = np.hstack([_std(X), np.ones((len(X), 1))])
    return X, y


def california():
    """California housing, standardised features, centred log-target."""
    from sklearn.datasets import fetch_california_housing
    X, y = fetch_california_housing(return_X_y=True)
    return X.astype(float), np.log(y)


def cal_binary():
    from sklearn.preprocessing import PolynomialFeatures
    X, y = california()
    X = (X - X.mean(0)) / X.std(0)
    Z = PolynomialFeatures(2, include_bias=False).fit_transform(X)
    Z = (Z - Z.mean(0)) / Z.std(0)
    return np.hstack([Z, np.ones((len(Z), 1))]), (y > np.median(y)).astype(float)


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def logit_loss(w, X, y, reg):
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * reg * w @ w)


def logit_grad(w, X, y, reg):
    return X.T @ (sigmoid(X @ w) - y) / len(y) + reg * w


def logit_hess(w, X, y, reg):
    p = sigmoid(X @ w); s = p * (1 - p)
    return (X * s[:, None]).T @ X / len(y) + reg * np.eye(len(w))


def newton_min(f, g, h, x0, tol=1e-10, it=200):
    """Damped Newton with Armijo backtracking (globally convergent for strongly convex f)."""
    x = x0.copy(); fx = f(x)
    for _ in range(it):
        gx = g(x); p = np.linalg.solve(h(x), gx); dec = float(gx @ p)
        if dec < 2 * tol ** 2 or np.linalg.norm(gx)<1.e-10: break
        a = 1.0
        while True:
            xn = x - a * p; fn = f(xn)
            if dec < 1.e-12 or fn <= fx - 0.25 * a * dec or a < 1e-12: break
            a *= 0.5
        x, fx = xn, fn
    return x


def logit_argmin(X, y, reg, w0=None, tol=1e-10, it=200):
    """Damped Newton (the objective is reg-strongly convex)."""
    w = np.zeros(X.shape[1]) if w0 is None else w0
    return newton_min(lambda v: logit_loss(v, X, y, reg), lambda v: logit_grad(v, X, y, reg),
                      lambda v: logit_hess(v, X, y, reg), w, tol, it)

def run(dest):
    dest.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(20261213)
    records=[]
    for name,loader,sizes in [("covertype",covertype_binary,[250*2**j for j in range(8)]),
                              ("california",cal_binary,[200*2**j for j in range(6)])]:
        X,y=loader()
        w=logit_argmin(X,y,REG)
        assert np.linalg.norm(logit_grad(w,X,y,REG))<1e-8
        f=logit_loss(w,X,y,REG)
        for n in sizes:
            for rep in range(20):
                ix=rng.integers(0,len(y),n)
                u=logit_argmin(X[ix],y[ix],REG,w0=w)
                assert np.linalg.norm(logit_grad(u,X[ix],y[ix],REG))<1e-8
                records.append(dict(dataset=name,n=n,rep=rep,d=X.shape[1],N=len(y),
                           gap=np.linalg.norm(u-w),excess=logit_loss(u,X,y,REG)-f))
        if name=="covertype":
            # The original run also drew a verifier and four starts between the sweeps.
            rng.integers(0,len(y),2000)
            rng.standard_normal((4,X.shape[1]))
    write(dest/"resolution.csv",records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
