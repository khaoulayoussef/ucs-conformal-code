"""Figure 1 (method schematic) and Figure 6 (model-free hard cases). Usage: python make_figures_reviewer.py  (run from code/)"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
BL, GR, LG = "#1f6f8b", "#9aa5b1", "#eef2f5"
# ---------- schematic of the method
fig, ax = plt.subplots(figsize=(6.6, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, t, fc=LG, ec=GR, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, fontweight="bold" if bold else "normal")
def arrow(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#444"))
box(1, 33, 15, 9, "Training set\n(labelled)"); box(22, 33, 21, 9, "Rule population\n(UCS or XCS)", fc="#dbeaf0", ec=BL, bold=True); arrow(16.5, 37.5, 21.5, 37.5)
box(1, 18, 15, 9, "Calibration set\n(labelled)"); box(22, 18, 21, 9, "Votes $V(x,y)$ and\nscore $s(x,y)$"); box(50, 18, 22, 9, "Class-wise threshold $q_y$\nfrom calibration scores\nof class $y$")
arrow(16.5, 22.5, 21.5, 22.5); arrow(43.5, 22.5, 49.5, 22.5); arrow(32.5, 32.5, 32.5, 27.6)
box(1, 3, 15, 9, "New case $x$"); box(22, 3, 21, 9, "Votes and score\n(same population)"); box(77, 3, 22, 9, "Prediction set\n$\\{y : s(x,y)\\leq q_y\\}$", fc="#dbeaf0", ec=BL, bold=True)
arrow(16.5, 7.5, 21.5, 7.5); arrow(43.5, 7.5, 76.5, 7.5); arrow(61, 17.6, 82, 12.6)
ax.text(60, 9.3, "compare with $q_y$", fontsize=6.8, color="#555", ha="center")
fig.tight_layout(); fig.savefig("../figures/fig0_pipeline.pdf"); plt.close()
# ---------- model-free hard cases
d = pd.read_csv("../data/reviewer_results.csv"); d = d[d.tuning == "default"]
try:
    from more_datasets2 import EXTRA; ex = set(EXTRA) | {"maternal", "student"}
except Exception: ex = {"banknote", "blood", "cmc", "diabetes", "ionosphere", "page_blocks", "pendigits", "phoneme", "maternal", "student"}
d = d[~d.dataset.isin(ex)]
fail = d.groupby(["dataset", "model"]).accuracy.apply(lambda a: (a < 0.5).mean() >= 0.9); bad = set(fail[fail].index)
d = d[[(a, b) not in bad for a, b in zip(d.dataset, d.model)]]
m = d[d.method.isin(["std", "aps"])].groupby(["model", "method", "dataset"]).cov_hard_knn.mean().groupby(["model", "method"]).mean().unstack()
order = ["LR", "SVM", "RF", "MLP", "GB", "kNN", "DT", "RIPPER", "UCS", "XCS"]; m = m.loc[order]; x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(6.2, 3.1))
ax.bar(x - 0.2, m["std"], 0.4, label="Standard score", color=GR); ax.bar(x + 0.2, m["aps"], 0.4, label="APS", color=BL)
ax.axhline(0.9, color="k", ls="--", lw=0.8); ax.text(len(order) - 0.5, 0.905, "target 0.90", ha="right", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(0.6, 1.0); ax.set_ylabel("Coverage on model-free hard cases"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, ncol=2)
fig.tight_layout(); fig.savefig("../figures/fig5_modelfree.pdf"); plt.close(); print(m.round(3))
