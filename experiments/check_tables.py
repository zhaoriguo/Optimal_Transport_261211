"""Check paired trials, including the closed excursion. Report the inputs of the paper tables."""
import csv
import sys
from pathlib import Path
import argparse
import json
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"r6"))
from report import band, read, column, save


def check(base, closed, out):
    meta = json.loads((base/"settings.json").read_text())
    grid = read(base/"trials.csv",meta,False)
    fresh = read(base/"followup/paired.csv",meta,True)
    with (closed/"excursions.csv").open(newline="",encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 400
    results = []
    for s in ("cold","warm"):
        key = (s,.1,128,5,16)
        arc = fresh[key+("arc",)]
        extra = fresh[key+("arc_then_back",)]
        assert np.allclose(column(arc,"raw_seed_error"),column(extra,"raw_seed_error"))
        print(s,"return minus arc",band(column(extra,"rounds")-column(arc,"rounds")))
        g = sorted([v for v in rows if v["start"]==s],key=lambda v:int(v["rep"]))
        assert np.array_equal(column(g,"rep"),column(arc,"rep"))
        for u in g:
            assert (u["start"],float(u["r"]),int(u["b"]),int(u["n"]),int(u["T"]))==key
            assert u["method"]=="excursion" and float(u["endpoint_displacement"])<1e-12
            k = int(u["exploit_rounds"])
            assert int(u["rounds"])==16+k<=200 and float(u["peak_update"])<=.100000001
            assert int(u["queries"])==80+k and int(u["explore_queries"])==80
            assert int(u["examples"])==80*128+k*meta["N"]
            assert int(u["hit"])==(float(u["relative_distance"])<=meta["epsilon"])
            assert int(u["hit"]) or k==184
        for method in ("fixed","diagonal","oracle","arc","ring","arc_return","arc_then_back","excursion"):
            if method in ("fixed","diagonal","oracle"):
                v=grid[s,.1,0,0,0,method]
            elif method=="excursion":
                v=g
            else:
                v=fresh[key+(method,)]
            avg,lo,hi=band(column(v,"rounds"))
            results.append(dict(start=s,method=method,reps=len(v),hits=int(column(v,"hit").sum()),
                              mean_capped_rounds=avg,lo=lo,hi=hi,calls=column(v,"queries").mean(),
                              passes=column(v,"examples").mean()/meta["N"],
                              error=column(v,"raw_seed_error").mean() if len(v)>1 else ""))
    save(out,results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,default=ROOT/"r6/results")
    p.add_argument("--closed",type=Path,default=ROOT/"closed")
    args=p.parse_args()
    if args.out.exists():
        p.error("Use a new output path.")
    check(args.base,args.closed,args.out)
