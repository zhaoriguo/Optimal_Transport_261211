"""Render the two RSI-OT comparisons from the published trial summaries."""
from pathlib import Path
import argparse
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

mpl.rcParams.update({"font.size":9.5, "axes.titlesize":10, "pdf.fonttype":42,
                     "axes.spines.right":False, "axes.spines.top":False,
                     "axes.labelpad":2.0, "legend.frameon":False, "legend.fontsize":8.2,
                     "xtick.labelsize":8.5, "ytick.labelsize":8.5, "lines.markersize":4})
BLUE, RUST, INK = "#0066A3", "#BB490E", "#263E41"

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def panels():
    fig, axes = plt.subplots(1,2,figsize=(6,2.72),layout="constrained")
    for a in axes:
        a.grid(axis="y",linewidth=.48,color="#d9dfe5")
        a.set_axisbelow(True)
    return fig, axes

def plot(src, dest):
    dest.mkdir(parents=True,exist_ok=True)
    results = [u for u in rows(src/"summary.csv") if float(u["sigma"])==.04 and int(u["kappa"])==16]
    fig,(a,b) = panels()
    for key,name,fmt,c in [("feedback","Recursive","o-",BLUE),("stale","First fit","s--",RUST),
                           ("inverse","Direct","^:",INK)]:
        data=[u for u in results if u["policy"]==key]
        t=np.array([int(u["T"]) for u in data])
        a.plot(t,[float(u["median"]) for u in data],fmt,c=c,label=name)
        if key=="feedback":
            steps=np.array([float(u["mean_steps"]) for u in data])
            for count,line,tag,hue in [(1,"o-","One task",BLUE),(10,"s--","Ten tasks",RUST)]:
                b.plot(t, t/count+steps, line,c=hue,label=tag)
    a.set_yscale("log")
    a.set_yticks([1,.3,.1,.03],[1,.3,.1,.03])
    a.set_ylabel(r"Median residual $\rho_G$")
    a.set_title("Quality of the rule")
    a.legend(loc="upper right",borderaxespad=0.15)
    b.axhline(74,ls=":",c=INK,label="Fixed scalar")
    b.set_ylabel("Mean rounds per task")
    b.set_title("Reusing a recursive rule")
    b.legend(loc="upper left",borderaxespad=0.05)
    for ax in (a,b):
        ax.set_xticks([8,40,72,104,136])
        ax.set_xlabel("Training rounds")
    fig.savefig(dest/"rsi_feedback.pdf",metadata={"CreationDate":None})
    plt.close(fig)

    results=rows(src/"interleaved_summary.csv")
    fig,axes=panels()
    for ax,metric,title in zip(axes,["verifier","latent"],["Verifier optimum","Full-data optimum"]):
        for size,fmt,c in [(1024,"s--",RUST),(8192,"o-",BLUE)]:
            data=[u for u in results if u["policy"]=="freeze" and int(u["size"])==size]
            x=np.array([int(u["rounds"]) for u in data])
            mid,lo,hi=[np.array([float(u[metric+"_"+stat]) for u in data]) for stat in ["diff","lo","hi"]]
            ax.fill_between(x,lo,hi,color=c,alpha=.15,lw=0)
            ax.plot(x,mid,fmt,c=c,label=f"{size:,} rows")
        ax.axhline(0,ls=":",lw=1,c=INK)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xlabel("Total rounds")
    axes[0].set_ylabel("Distance saved by revising")
    axes[0].legend(loc="best")
    fig.savefig(dest/"rsi_verifier.pdf",metadata={"CreationDate":None})
    plt.close(fig)

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    args=argparse.ArgumentParser()
    args.add_argument("--data",type=Path,default=here/"rsi")
    args.add_argument("--out",type=Path,required=True)
    args=args.parse_args()
    plot(args.data,args.out)
