"""Run from repository root after uncertainty.py and monitor.py."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path("results")
mpl.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
colors = ["#183955", "#bc4b19"]
def save(fig, name):
    for extension in ["png", "pdf"]:
        fig.savefig(out / (name+"."+extension), dpi=600, metadata={"Creator":"NHANES analysis"})
    plt.close(fig)

groups = pd.read_csv(out/"later_groups.csv").query("model=='XGB'")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.35), sharey=True)
labels = ["Mexican American", "Other Hispanic", "Non-Hispanic White",
          "Non-Hispanic Black", "Non-Hispanic Asian", "Other / multiracial"]
for ax, field, title in zip(axes, ["coverage","both"], ["Observed label covered (%)","Both labels returned (%)"]):
    pairs = groups.pivot(index="group",columns="method",values=field).sort_index()*100
    assert list(pairs.index)==[1,2,3,4,6,7]
    ax.hlines(range(6),pairs.mondrian,pairs.guarded,color="0.65",lw=2)
    for m,c,s in zip(["mondrian","guarded"],colors,["o","x"]):
        ax.scatter(pairs[m],range(6),marker=s,color=c,label=m.title(),s=58 if s=="o" else 32,
                   facecolors="none" if s=="o" else c,zorder=3)
    ax.set_yticks(range(6),labels)
    ax.set_ylim(5.6,-.6)
    ax.set_title(title,fontsize=11)
    ax.grid(axis="x",alpha=.22)
    ax.tick_params(length=0,pad=5)
axes[0].axvline(90,ls="--",color="0.5")
fig.subplots_adjust(left=.23,right=.98,bottom=.24,top=.88,wspace=.18)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
save(fig,"coverage")

data = pd.read_csv(out/"monitor.csv").query("cycle=='L'").groupby("threshold").sum()
fig, ax = plt.subplots(figsize=(7.5,3.1))
for k,c,s,label in zip(["strict","relaxed"],colors,["o","s"],["Training radius","Twice training radius"]):
    ax.plot(data.index,100*data[k]/data.high,marker=s,color=c,label=label)
ax.set(xticks=data.index,ylim=(50,100),ylabel="Feasible among flagged (%)",xlabel="Logistic score cutoff")
ax.grid(axis="y",alpha=.22)
ax.legend(loc="lower center",ncol=2,frameon=False)
fig.tight_layout()
save(fig,"thresholds")
