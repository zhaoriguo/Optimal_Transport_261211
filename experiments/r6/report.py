"""Validate R6 budget accounting. Recreate the grid and paired Monte Carlo summaries."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t as student


def column(group, name):
    return np.array([float(row[name]) for row in group])


def band(x):
    avg = np.mean(x)
    half = student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else 0.
    return np.round([avg, avg-half, avg+half], 9)


def read(path, meta, followup):
    groups = defaultdict(list)
    with path.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s, r, b, n, T, method = (row["start"],float(row["r"]),int(row["b"]),
                                      int(row["n"]),int(row["T"]),row["method"])
            k = int(row["exploit_rounds"])
            extra = 5 if method == "arc_then_back" else 0
            assert int(row["rounds"]) == T+k+extra <= meta["max_total_rounds"]
            assert int(row["examples"]) == n*T*b+k*meta["N"]
            assert int(row["queries"]) == n*T+k and int(row["explore_queries"]) == n*T
            assert float(row["peak_update"]) <= r+1e-9
            assert int(row["hit"]) == (float(row["relative_distance"]) <= meta["epsilon"])
            assert int(row["hit"]) or int(row["rounds"]) == meta["max_total_rounds"]
            assert float(row["loss_gap"]) >= -1e-12
            if method in ("ring","arc_return"):
                assert float(row["endpoint_displacement"]) < 1e-10
            if extra:
                assert np.ceil(float(row["endpoint_displacement"])/r) == extra
            groups[s,r,b,n,T,method].append(row)
    for key, v in groups.items():
        v.sort(key=lambda row:int(row["rep"]))
        ids = range(10000,10200) if followup else range(meta["reps"] if key[4] else 1)
        assert [int(row["rep"]) for row in v] == list(ids)
        if key[-1] == "arc_then_back":
            assert np.array_equal(column(v,"raw_seed_error"),
                                  column(groups[key[:-1]+("arc",)],"raw_seed_error"))
    assert len(groups) == (8 if followup else 308)
    return groups


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarise(grid, fresh, N, out):
    summaries, comparisons = [], []
    for label, groups in (("grid",grid),("followup",fresh)):
        for (s,r,b,n,T,m), v in sorted(groups.items()):
            fields = dict(sample=label,start=s,r=r,b=b,n=n,T=T,method=m,reps=len(v))
            rounds = column(v,"rounds")
            avg, lo, hi = band(rounds)
            fixed = grid[s,r,0,0,0,"fixed"][0]
            diagonal = grid[s,r,0,0,0,"diagonal"][0]
            hit = column(v,"hit")
            examples = column(v,"examples")
            summaries.append(dict(**fields,hits=int(hit.sum()),mean_capped_rounds=avg,
                    lo=lo,hi=hi,mean_queries=column(v,"queries").mean(),
                    mean_examples=examples.mean(),passes=examples.mean()/N,
                    mean_raw_error=column(v,"raw_seed_error").mean() if T else "",
                    median_loss_gap=np.median(column(v,"loss_gap")),
                    endpoint=column(v,"endpoint_displacement").mean(),
                    faster_fixed=int(np.sum((rounds < int(fixed["rounds"])) & (hit==1))),
                    faster_diagonal=int(np.sum((rounds < int(diagonal["rounds"])) & (hit==1)))))
            if not T:
                continue
            refs = ["last" if n==20 else "ring"]
            if m == "arc_then_back":
                refs.append("arc")
            for ref in refs:
                if m == ref:
                    continue
                control = groups[s,r,b,n,T,ref]
                for what in ["rounds","raw_seed_error","examples","hit"]:
                    avg, lo, hi = band(column(v,what)-column(control,what))
                    comparisons.append(dict(**fields,reference=ref,outcome=what,
                                            mean_difference=avg,lo=lo,hi=hi))
    save(out/"summary.csv",summaries)
    save(out/"paired_effects.csv",comparisons)


def plot(grid, out):
    plt.rcParams.update({"font.size":9.2, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#81909C","axes.titlecolor":"#142b43",
                         "text.color":"#142b43", "axes.labelcolor":"#223951",
                         "xtick.color":"#405265","ytick.color":"#405265"})
    fig, axes = plt.subplots(2,2,figsize=(5.9,4.05),sharex=True,sharey="row")
    fig.subplots_adjust(left=.132,bottom=.16,right=.98,top=.821,wspace=.125,hspace=.22)
    methods = [("arc","Open arc","#00679A","o","-"),("ring","Ring","#BB4E1E","s","-"),
               ("arc_return","Arc + return","#167361","^","--")]
    horizons = [4,8,16,32,64]
    for j, s in enumerate(["cold","warm"]):
        a, z = axes[:,j]
        a.set_title(["(a)  Cold start","(b)  Warm start"][j], loc="left", pad=8,
                    fontsize=10,weight="bold")
        for ax in [a,z]:
            ax.set_axisbelow(True)
            ax.set_xscale("log",base=2)
            ax.grid(axis="y",lw=.6,color="#DBE3EB")
            ax.set_xticks(horizons, labels=[str(h) for h in horizons])
            ax.set_xlim(3.5,73)
        for m,label,c,mk,ls in methods:
            sets=[grid[s,.1,128,5,t,m] for t in horizons]
            avg, lo, hi = np.stack([band(column(v,"rounds")) for v in sets]).T
            a.fill_between(horizons,lo,hi,color=c,alpha=.105,linewidth=0)
            a.plot(horizons,avg,color=c,marker=mk,lw=1.85,ls=ls,label=label,ms=5,mfc="white",mew=1.3)
            z.plot(horizons,[column(v,"hit").mean() for v in sets],
                   color=c,marker=mk,lw=1.85,ls=ls,ms=5,mfc="white",mew=1.3)
        for key,style in [("fixed",":"),("diagonal","-.")]:
            baseline = int(grid[s,.1,0,0,0,key][0]["rounds"])
            a.axhline(baseline,lw=1.3,color="#4a5664",ls=style)
        a.set(ylim=(25,210),yticks=[40,80,120,160,200])
        z.set(ylim=(-.055,1.07),yticks=[0,.25,.5,.75,1.])
        z.set_yticklabels(["0","25","50","75","100"])
        z.set_xlabel("Exploration rounds $T$")
    axes[0,0].set_ylabel("Capped rounds")
    axes[1,0].set_ylabel("Reached target (%)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    handles += [Line2D([0],[0],lw=1.3,color="#4a5664",ls=ls) for ls in [":","-."]]
    fig.legend(handles, labels+["Fixed","Diagonal"],loc="upper center",bbox_to_anchor=(.50,.995),
               ncol=5,frameon=False,fontsize=9,handlelength=1.55,columnspacing=.95,handletextpad=.38)
    fig.savefig(out/"r6_budget.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path(__file__).resolve().parent/"results")
    p.add_argument("--out",type=Path,required=True)
    opt = p.parse_args()
    meta = json.loads((opt.input/"settings.json").read_text(encoding="utf-8"))
    assert not meta["smoke"]
    grid = read(opt.input/"trials.csv",meta,False)
    fresh = read(opt.input/"followup"/"paired.csv",meta,True)
    opt.out.mkdir(parents=True,exist_ok=False)
    summarise(grid,fresh,meta["N"],opt.out)
    plot(grid,opt.out)
