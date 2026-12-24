import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("../data/mondrian_results.csv"); a = d[(d.score == "aps") & (d.group == "conf") & (d.method.isin(["aps_class", "mond_g"]))]
m = a.groupby(["model", "method"])[["ssc", "wsc"]].mean(); models = ["UCS", "XCS", "RF", "GB"]
plt.rcParams.update({"font.size": 9}); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
for ax, k, t in zip(axs, ["ssc", "wsc"], ["Size-stratified coverage", "Worst-slice coverage"]):
    x = np.arange(len(models)); w = 0.38
    ax.bar(x - w/2, [m.loc[(q, "aps_class"), k] for q in models], w, color="#9aa3ad", label="Class-wise threshold (APS)")
    ax.bar(x + w/2, [m.loc[(q, "mond_g"), k] for q in models], w, color="#1f6f8b", label="Group-wise threshold (Mondrian)")
    ax.axhline(0.9, ls="--", lw=0.8, color="k"); ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(0.6, 1.0); ax.set_title(t, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Coverage (target 0.90)"); axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.1, 1.28), ncol=2, fontsize=8)
fig.tight_layout(); fig.savefig("../figures/fig6_mondrian.pdf", bbox_inches="tight")
