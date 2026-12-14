"""Small numerical checks independent of the fitted performance claims."""
import unittest
from pathlib import Path
import csv

from run import D, SEED, plans, steps, fit, world, one_cell, np


class Protocol(unittest.TestCase):
    def test_geometry(self):
        for n,T in ((1,16),(5,4),(5,16),(20,8)):
            for name,p in plans(n,T,.1).items():
                x = p.reshape(-1,D)
                self.assertEqual(np.linalg.matrix_rank(x-x.mean(0)), D)
                self.assertLessEqual(np.max(np.linalg.norm(np.diff(
                    p,axis=1,prepend=np.zeros((n,1,D))),axis=2)),.1000000001)
                if name in ("ring","arc_return"):
                    np.testing.assert_allclose(p[:,-1,:],0,atol=1e-12)
                H = np.diag(np.arange(1,D+1)) + .01*np.ones((D,D))
                np.testing.assert_allclose(fit(x,x@H+.32),H,atol=1e-10)

    def test_trust_region(self):
        # Check stationarity, dual feasibility, primal feasibility and complementarity.
        rng = np.random.default_rng(SEED)
        G = rng.normal(size=(20,D))*np.logspace(-4,2,20)[:,None]
        Q = rng.normal(size=(20,D,D))
        B = Q.transpose(0,2,1)@Q + .1*np.eye(D)
        val,U = np.linalg.eigh(B)
        step = steps(G,val,U,.1)
        norm = np.linalg.norm(step,axis=1)
        grad = np.einsum("bij,bj->bi",B,step) + G
        theta = -(grad*step).sum(1)/norm**2
        self.assertLessEqual(norm.max(),.100000001)
        self.assertGreaterEqual(theta.min(),-1e-8)
        np.testing.assert_allclose(grad+theta[:,None]*step,0,atol=1e-8)
        np.testing.assert_allclose(theta*(norm-.1),0,atol=1e-7)

    def test_replay(self):
        W = world()
        root = Path(__file__).parent/"results"
        for fresh,fn in [(False,"trials.csv"),(True,"followup/paired.csv")]:
            with (root/fn).open(encoding="utf-8", newline="") as f:
                ref = {(x["start"],x["method"],int(x["rep"])):x for x in csv.DictReader(f)
                       if x["n"]=="5" and x["r"]=="0.1" and x["T"]=="16" and x["b"]=="128"}
            for start in ("cold","warm"):
                for u in one_cell(W,(start,.1,128,5,16,3),offset=10000 if fresh else 0,
                                  return_control=fresh):
                    actual = ref[start,u["method"],u["rep"]]
                    for k in ("rounds","examples","queries","hit","raw_seed_error","loss_gap"):
                        self.assertAlmostEqual(float(actual[k]),u[k],places=9)


if __name__ == "__main__":
    unittest.main()
