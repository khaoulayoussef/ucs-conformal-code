"""Compares ens5 with each control at EQUAL COVERAGE (alpha sweep + interpolation). Negative = ensemble gives shorter sets.
Claim 'the ensemble is a real method' only if it beats single_5x_it AND single_N2500 (more than 2 standard errors, shorter on most datasets)."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv("control_results.csv"); m = d.groupby(["dataset", "method", "alpha"])[["coverage", "size"]].mean().reset_index()
def size_at(ds, method, cov):
    g = m[(m.dataset == ds) & (m.method == method)].sort_values("coverage")
    return np.interp(cov, g.coverage, g["size"]) if g.coverage.min() <= cov <= g.coverage.max() else np.nan
rows = []; per = []
for ctrl in ("single", "single_5x_it", "single_N2500"):
    xs = []
    for ds in sorted(d.dataset.unique()):
        e = m[(m.dataset == ds) & (m.method == "ens5") & (m.alpha == 0.1)].iloc[0]; df = e["size"] - size_at(ds, ctrl, e.coverage); xs.append(df); per.append(dict(control=ctrl, dataset=ds, diff=round(df, 3)))
    x = np.array([v for v in xs if not np.isnan(v)]); se = x.std(ddof=1) / np.sqrt(len(x))
    rows.append(dict(control=ctrl, n=len(x), mean_diff=round(x.mean(), 3), se=round(se, 3), ens_shorter_on=f"{(x < 0).sum()}/{len(x)}", p=round(wilcoxon(x).pvalue, 4), PASSES=bool(x.mean() < -2 * se and (x < 0).mean() >= 0.7)))
print(pd.DataFrame(rows).to_string(index=False))
print("\naccuracy / hard-case coverage / fit seconds (means over datasets):")
print(d[d.alpha == 0.1].groupby("method")[["acc", "coverage", "cov_lc20", "size", "fit_s"]].mean().round(3).to_string())
pd.DataFrame(per).to_csv("control_by_dataset.csv", index=False)
