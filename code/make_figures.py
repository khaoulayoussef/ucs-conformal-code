"""Makes the three figures of the paper from data/*.csv.  Usage: python make_figures.py   (run from the code/ folder)"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("../data/paper_results_v3.csv")
frac = d[d.method=="aps"].groupby(["dataset","model"]).accuracy.apply(lambda x:(x<0.5).mean())
bad = [k for k,v in frac.items() if v>=0.9]
d = d[~d.set_index(["dataset","model"]).index.isin(bad)]
plt.rcParams.update({"font.size":9,"figure.dpi":150})
# Fig 1: hard-case coverage, standard vs APS
order=["LR","SVM","RF","MLP","kNN","UCS","XCS"]
m=d[d.method.isin(["std","aps"])].groupby(["model","method","dataset"]).cov_lc20.mean().groupby(["model","method"]).mean().unstack().loc[order]
x=np.arange(len(order)); fig,ax=plt.subplots(figsize=(5.2,3));
ax.bar(x-0.2,m["std"],0.4,label="Standard score",color="#9aa5b1"); ax.bar(x+0.2,m["aps"],0.4,label="APS",color="#1f6f8b")
ax.axhline(0.9,color="k",ls="--",lw=0.8); ax.text(len(order)-0.5,0.905,"target 0.90",ha="right",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(0.6,1.0); ax.set_ylabel("Hard-case coverage"); ax.legend(loc="lower right",frameon=False)
fig.tight_layout(); fig.savefig("../figures/fig1_hardcase.pdf"); plt.close()
# Fig 2: matched coverage, ES-APS minus APS size per dataset (UCS)
f=pd.read_csv("../data/fair_results_v3.csv"); rows=[]
for ds,g in f.groupby("dataset"):
    mm=g.groupby(["method","alpha"])[["coverage","size"]].mean().reset_index()
    a=mm[mm.method=="APS"].sort_values("coverage"); e=mm[(mm.method=="ES-APS")&(mm.alpha==0.1)].iloc[0]
    if a.coverage.min()<=e.coverage<=a.coverage.max():
        rows.append((ds,e["size"]-np.interp(e.coverage,a.coverage,a["size"])))
R=pd.DataFrame(rows,columns=["ds","diff"]).sort_values("diff")
fig,ax=plt.subplots(figsize=(5.2,3)); ax.barh(R.ds,R["diff"],color=["#1f6f8b" if v<0 else "#c0504d" for v in R["diff"]])
ax.axvline(0,color="k",lw=0.8); ax.set_xlabel("Set size, ES-APS minus APS, at equal coverage (labels)"); fig.tight_layout(); fig.savefig("../figures/fig2_matched.pdf"); plt.close()
# Fig 3: conflict vs other cases
d["other"]=(d.coverage-d.share_conflict*d.cov_conflict)/(1-d.share_conflict)
s=d[d.model.isin(["UCS","XCS"])&d.method.isin(["std","aps"])].groupby(["model","method","dataset"])[["cov_conflict","other"]].mean().groupby(["model","method"]).mean()
fig,axs=plt.subplots(1,2,figsize=(5.2,2.8),sharey=True)
for ax,mod in zip(axs,["UCS","XCS"]):
    v=s.loc[mod]; w=0.35
    ax.bar([0-w/2,1-w/2],[v.loc["std","cov_conflict"],v.loc["std","other"]],w,color="#9aa5b1",label="Standard score")
    ax.bar([0+w/2,1+w/2],[v.loc["aps","cov_conflict"],v.loc["aps","other"]],w,color="#1f6f8b",label="APS")
    ax.axhline(0.9,color="k",ls="--",lw=0.8); ax.set_xticks([0,1]); ax.set_xticklabels(["Conflict","Other"]); ax.set_title(mod); ax.set_ylim(0.7,1.0)
axs[0].set_ylabel("Coverage"); axs[0].legend(frameon=False,loc="lower right",fontsize=7); fig.tight_layout(); fig.savefig("../figures/fig3_conflict.pdf"); plt.close()
print(m.round(3)); print(R.round(2)); print(s.round(3))
# Fig 4: pooled populations (5 UCS) vs three controls, set size difference at equal coverage, per dataset
c = pd.read_csv("../data/control_by_dataset.csv").pivot(index="dataset", columns="control", values="diff")
c = c[["single", "single_5x_it", "single_N2500"]].sort_values("single")
lab = {"single": "One UCS", "single_5x_it": "One UCS, 5x training", "single_N2500": "One UCS, 2500 rules"}; col = ["#1f6f8b", "#9aa5b1", "#d9a441"]
fig, ax = plt.subplots(figsize=(5.2, 4.2)); h = 0.26; y = np.arange(len(c))
for j, k in enumerate(c.columns): ax.barh(y + (j - 1) * h, c[k], h, label=lab[k], color=col[j])
ax.set_yticks(y); ax.set_yticklabels(c.index); ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Set size, pooled populations minus control, at equal coverage (labels)")
ax.legend(frameon=False, fontsize=7, loc="upper left"); fig.tight_layout(); fig.savefig("../figures/fig4_ensemble.pdf"); plt.close()
