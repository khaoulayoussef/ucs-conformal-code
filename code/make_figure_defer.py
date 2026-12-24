import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("../data/saps_more_results.csv"); e = pd.read_csv("../data/defer_results.csv")
e = e[e.kind.isin(["aps","defer_conflict","defer_random"])].copy(); e["f"] = e.param.where(e.kind!="aps",0.0)
m = e.groupby(["model","kind","f"])[["accuracy_kept","size","coverage"]].mean().reset_index()
models=["UCS","XCS","RF","GB"]; col={"UCS":"#c0392b","XCS":"#e67e22","RF":"#1f6f8b","GB":"#2c3e50"}
plt.rcParams.update({"font.size":9}); fig,axs=plt.subplots(1,3,figsize=(7.4,2.7))
for mo in models:
    c=m[(m.model==mo)&(m.kind!="defer_random")].sort_values("f"); r=m[(m.model==mo)&(m.kind=="defer_random")].sort_values("f")
    base=m[(m.model==mo)&(m.kind=="aps")]
    r=pd.concat([base,r]).sort_values("f")
    for ax,k in zip(axs,["accuracy_kept","size","coverage"]):
        ax.plot(c.f,c[k],"-o",ms=3,color=col[mo],label=mo); ax.plot(r.f,r[k],":",lw=1,color=col[mo])
for ax,t in zip(axs,["Accuracy of cases kept","Mean set size","Coverage of cases kept"]):
    ax.set_title(t,fontsize=9); ax.set_xlabel("Share deferred to the expert"); ax.set_xticks([0,.2,.4,.6])
    for s in ("top","right"): ax.spines[s].set_visible(False)
axs[2].axhline(0.9,ls="--",lw=0.8,color="k"); axs[2].set_ylim(0.85,0.95)
axs[0].legend(frameon=False,fontsize=8,loc="lower right")
fig.text(0.5,-0.03,"Solid: most conflicting cases deferred. Dotted: random cases deferred (control).",ha="center",fontsize=8)
fig.tight_layout(); fig.savefig("../figures/fig7_defer.pdf",bbox_inches="tight")
