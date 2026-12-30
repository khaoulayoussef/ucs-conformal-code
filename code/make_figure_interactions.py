"""Figure 12: planned test on simulated interactions. Usage: python make_figure_interactions.py ../data/confirm_results.csv ../figures/fig12_interactions.pdf"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
D = pd.read_csv(sys.argv[1]).groupby(["kind", "dataset", "model"]).mean(numeric_only=True); S = D["size"].unstack(); K = ["2way", "3way", "het"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=.3)); r = np.random.RandomState(1)
ax[0].axhspan(-.05, .05, color="0.92", zorder=0); ax[0].axhline(0, color="0.4", lw=.8)
for i, k in enumerate(K):
    d = (S.loc[k].UCS_es_aps - S.loc[k].TabPFN).values
    ax[0].plot(i + r.uniform(-.13, .13, len(d)), d, "o", ms=4.5, color="#1f5fa8", alpha=.75, mec="white", mew=.4); ax[0].plot([i - .25, i + .25], [d.mean()] * 2, color="k", lw=2)
ax[0].set_xticks(range(3), ["2-way\n(10 datasets)", "3-way\n(14 datasets)", "Two groups\n(6 datasets)"]); ax[0].set(xlim=(-.5, 2.6), ylim=(-.37, .1)); ax[0].set_ylabel("Set size, UCS minus TabPFN (labels)")
ax[0].text(2.58, -.2, "bar: mean\ngrey: margin of\n0.05 labels", ha="right", va="top", fontsize=7.5, color="#444")
F = D.features_found.unstack().groupby("kind").mean()
for m, l, c, mk, s in [("UCS_es_aps", "UCS rules", "#1f5fa8", "o", -.18), ("GB_tuned", "Boosting", "#c45a1a", "s", -.06), ("RF_tuned", "Random forest", "#3a7d44", "^", .06), ("MLP_tuned", "MLP", "#6b6b6b", "D", .18)]:
    ax[1].plot(np.arange(3) + s, F.loc[K, m], mk, ms=6, color=c, label=l)
ax[1].set_xticks(range(3), ["2-way", "3-way", "Two groups"]); ax[1].set(xlim=(-.5, 2.5), ylim=(0, 1.06)); ax[1].set_ylabel("Share of true features found"); ax[1].legend(loc="lower left")
for a, l in zip(ax, "ab"): a.text(-.16, 1.03, l, transform=a.transAxes, fontsize=10, fontweight="bold")
fig.savefig(sys.argv[2], bbox_inches="tight"); 
