"""Reads new_idea_results.csv. For every dataset: size of each method AT THE SAME COVERAGE as the reference, by interpolating
the alpha sweep (same method as the fair test). Reference = APS, and also = ES-APS (c=0.1).
Stop rule: a new method is worth a paragraph in the paper only if it beats the reference by more than 2 standard errors
(over datasets) AND is shorter on at least 3 of the hard datasets (dermatology, ctg_nsp, glass, ecoli, yeast, vehicle, segmentation).
Usage: python analyze_new.py"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv("new_idea_results.csv"); HARD = {"dermatology", "ctg_nsp", "glass", "ecoli", "yeast", "vehicle", "segmentation"}
m = d.groupby(["dataset", "method", "alpha"])[["coverage", "size"]].mean().reset_index()
def size_at(ds, method, cov):
    g = m[(m.dataset == ds) & (m.method == method)].sort_values("coverage")
    return np.interp(cov, g.coverage, g["size"]) if g.coverage.min() <= cov <= g.coverage.max() else np.nan
out = []
for ref in ("aps", "es_aps"):
    for meth in ("es_aps", "es_aps_auto", "ens_aps", "ens_es_aps", "ens_es_aps_auto"):
        if meth == ref: continue
        for ds in sorted(d.dataset.unique()):
            e = m[(m.dataset == ds) & (m.method == meth) & (m.alpha == 0.1)].iloc[0]
            out.append(dict(ref=ref, method=meth, dataset=ds, diff=e["size"] - size_at(ds, ref, e.coverage), hard=ds in HARD))
R = pd.DataFrame(out).dropna()
rows = []
for (ref, meth), g in R.groupby(["ref", "method"]):
    x = g["diff"].values; se = x.std(ddof=1) / np.sqrt(len(x)); h = g[g.hard]
    rows.append(dict(reference=ref, method=meth, n=len(x), mean_diff=round(x.mean(), 3), se=round(se, 3), shorter_on=f"{(x < 0).sum()}/{len(x)}",
                     hard_shorter=f"{(h['diff'] < 0).sum()}/{len(h)}", p=round(wilcoxon(x).pvalue, 4) if len(x) > 5 and np.any(x != 0) else np.nan,
                     PASSES_STOP_RULE=bool(x.mean() < -2 * se and (h["diff"] < 0).sum() >= 3)))
print(pd.DataFrame(rows).to_string(index=False)); R.round(3).to_csv("new_idea_by_dataset.csv", index=False)
print("\nper dataset: new_idea_by_dataset.csv")
