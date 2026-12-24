import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("size_dist_results.csv") if __import__("os").path.exists("size_dist_results.csv") else pd.read_csv("../data/size_dist_results.csv")
m = d.groupby(["model", "kind"])[["s0", "s1", "s2", "s3p"]].mean()
models = ["UCS", "XCS", "RF", "GB"]; labs = ["0 labels", "1 label", "2 labels", "3 or more"]; cols = ["#bdc3c7", "#1f6f8b", "#e6b422", "#c0392b"]
plt.rcParams.update({"font.size": 9}); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, kind, t in zip(axs, ["aps", "saps"], ["APS", "Rank-based score (SAPS, $\\lambda=1$)"]):
    bot = np.zeros(len(models))
    for c, l, col in zip(["s0", "s1", "s2", "s3p"], labs, cols):
        v = np.array([m.loc[(q, kind), c] for q in models]); ax.bar(models, v, bottom=bot, color=col, label=l); bot += v
    ax.set_title(t, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Share of test cases"); axs[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig("../figures/fig10_sizes.pdf", bbox_inches="tight")
