import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f=pd.read_csv("../data/fair_results_v3.csv"); m=f.groupby(["method","alpha"])[["coverage","size"]].mean().reset_index()
plt.rcParams.update({"font.size":9}); fig,axs=plt.subplots(1,2,figsize=(6.4,2.7))
col={"APS":"#c0392b","ES-APS":"#1f6f8b"}
for k,c in col.items():
    s=m[m.method==k]; axs[0].plot(1-s.alpha,s.coverage,"-o",ms=3,color=c,label=k); axs[1].plot(s.coverage,s["size"],"-o",ms=3,color=c,label=k)
axs[0].plot([0.75,0.95],[0.75,0.95],"k--",lw=0.8); axs[0].set_xlabel("Target coverage $1-\\alpha$"); axs[0].set_ylabel("Observed coverage"); axs[0].set_title("Coverage against target",fontsize=9)
axs[1].set_xlabel("Observed coverage"); axs[1].set_ylabel("Mean set size"); axs[1].set_title("Set size at the same coverage",fontsize=9)
axs[0].legend(frameon=False,fontsize=8)
for a in axs:
    for s in ("top","right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("../figures/fig8_alpha.pdf",bbox_inches="tight")
