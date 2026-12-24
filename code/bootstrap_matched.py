"""Bootstrap confidence intervals for the matched-coverage comparisons.  Resamples the REPEATS (seeds) within each dataset, recomputes
the equal-coverage set-size difference, then averages over datasets.  Usage: python bootstrap_matched.py [B=2000]
Needs fair_results_v3.csv (ES-APS vs APS) and control_results.csv (pooled populations vs controls), both with an alpha sweep."""
import sys, numpy as np, pandas as pd
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; rng = np.random.RandomState(0)
def size_at(g, cov):
    g = g.sort_values("coverage"); return np.interp(cov, g.coverage, g["size"]) if g.coverage.min() <= cov <= g.coverage.max() else np.nan
def diff_ds(d, new, ref, seeds):
    sub = d[d.seed.isin(seeds)] if seeds is not None else d
    w = sub.groupby(["method", "alpha"])[["coverage", "size"]].mean().reset_index()
    e = w[(w.method == new) & (w.alpha == 0.1)]
    if e.empty: return np.nan
    e = e.iloc[0]; return e["size"] - size_at(w[w.method == ref], e.coverage)
def run(path, comparisons):
    d = pd.read_csv(path); out = []
    for new, ref in comparisons:
        per = {}
        for ds, g in d.groupby("dataset"):
            seeds = np.array(sorted(g.seed.unique())); point = diff_ds(g, new, ref, None)
            if np.isnan(point): continue
            boots = []
            for _ in range(B):
                s = rng.choice(seeds, len(seeds), replace=True)
                gg = pd.concat([g[g.seed == x].assign(seed=i) for i, x in enumerate(s)])
                boots.append(diff_ds(gg, new, ref, None))
            per[ds] = (point, np.array(boots))
        pts = np.array([v[0] for v in per.values()]); M = np.array([v[1] for v in per.values()])
        mean_b = np.nanmean(M, axis=0); lo, hi = np.nanpercentile(mean_b, [2.5, 97.5])
        out.append(dict(file=path, new=new, ref=ref, datasets=len(per), mean_diff=round(pts.mean(), 3), ci95=f"[{lo:.3f}, {hi:.3f}]",
                        datasets_ci_below0=sum(np.nanpercentile(v[1], 97.5) < 0 for v in per.values())))
        pd.DataFrame([dict(dataset=k, diff=round(v[0], 3), lo=round(np.nanpercentile(v[1], 2.5), 3), hi=round(np.nanpercentile(v[1], 97.5), 3)) for k, v in per.items()]).to_csv(f"boot_{new}_vs_{ref}.csv", index=False)
    return out
res = run("fair_results_v3.csv", [("ES-APS", "APS")])
res += run("control_results.csv", [("ens5", "single"), ("ens5", "single_5x_it"), ("ens5", "single_N2500")])
print(pd.DataFrame(res).to_string(index=False)); print("per-dataset intervals: boot_*.csv")
