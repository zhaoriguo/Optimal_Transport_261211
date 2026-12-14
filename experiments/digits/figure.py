"""Create the two-panel figure for the online appendix."""
from pathlib import Path
import csv
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter, FixedLocator


def read(source):
    with source.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def draw(source, destination):
    destination.mkdir(exist_ok=False, parents=True)
    measurements = read(source / "reference" / "measurements.csv")
    grid = read(source / "checks" / "grid.csv")
    plt.rcParams.update({"font.size":9.2, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#798795",
                         "axes.labelcolor":"#213449", "axes.titlecolor":"#162b42", "text.color":"#142639",
                         "xtick.color":"#394d60", "ytick.color":"#394d60"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.9, 2.92), layout="constrained")
    blue, orange, green = "#155F91", "#B54C22", "#117765"
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(which="major", axis="y", lw=.6, color="#d6dee6")
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Rounds $T$")
    a.set_title("(a)  Rays, 16 workers", loc="left", fontsize=10, weight="bold", pad=10)
    a.set(xscale="log", yscale="log", ylabel="Frobenius RMSE", xlim=(.85,370), ylim=(.00015,5))
    a.set_xticks([1,4,16,64,256], labels=["1","4","16","64","256"])
    a.set_yticks([.001,.01,.1,1], labels=[".001",".01",".1","1"])
    a.axvline(34, color="#8C9AA4", lw=1, ls=":")
    for key, label, col, mk in [
            ("minibatch","Minibatch",orange,"o"), ("gaussian","Gaussian",blue,"o"),
            ("frozen","Frozen noise",green,"x")]:
        rows = [z for z in measurements if z["estimate"] == "pooled" and z["noise"] == key]
        xx = [int(z["T"]) for z in rows]
        if key != "frozen":
            a.plot(xx, [float(z["predicted_rms_fro"]) for z in rows], lw=1.55, color=col)
        a.plot(xx, [float(z["rms_fro"]) for z in rows], lw=0, color=col,
               marker=mk, ms=5 if mk=="o" else 3.5, mfc="white", mew=1.15, label=label)
    a.annotate("$T=34$", xy=(34,.85), xytext=(47,.85), va="center", fontsize=9,
               color="#435567", arrowprops={"arrowstyle":"-", "color":"#8592A0"})
    a.legend(loc="lower left", frameon=False, fontsize=9, handlelength=.9, borderaxespad=0, labelspacing=.18, handletextpad=.3)
    b.set_title("(b)  Paths, 4 workers", loc="left", fontsize=10, weight="bold", pad=10)
    b.set(xscale="log", yscale="log", ylabel="Mean operator error",
          xlim=(15,86), ylim=(.012,.34))
    b.set_xticks([16,24,32,48,80], labels=list(map(str,[16,24,32,48,80])))
    b.yaxis.set_major_locator(FixedLocator([.025,.05,.1,.2,.3]))
    b.yaxis.set_major_formatter(ScalarFormatter())
    b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.xaxis.set_minor_formatter(plt.NullFormatter())
    for design, label, color, marker, ls, ms in [
            ("arc","Open arc",blue,"o","-",4.3),
            ("ring","Ring",orange,"s","-",5.5),
            ("arc_return","Arc + return",green,"x","--",4.3)]:
        rows = [v for v in grid if v["n"]=="4" and v["design"]==design and v["tolerance"]=="0.125"]
        b.plot([int(v["T"]) for v in rows], [float(v["mean_op"]) for v in rows],
               lw=1.65, marker=marker, ms=ms, ls=ls, color=color, label=label, mfc="white", mew=1.25)
    ref = json.loads((source / "checks" / "baseline.json").read_text(encoding="utf-8"))
    b.axhline(ref["isotropic_error"], lw=1.1, color="#5B6772", ls=":")
    b.text(83,.103,"Zero queries", ha="right", fontsize=9, color="#435567")
    b.legend(loc="lower left", fontsize=9, frameon=False, handlelength=1.5, borderaxespad=0, labelspacing=.18, handletextpad=.35)
    fig.savefig(destination / "digits_diagnostic.pdf", metadata={"CreationDate":None})
    fig.savefig(destination / "digits_diagnostic.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="New directory")
    draw(Path(__file__).resolve().parent, p.parse_args().out)
