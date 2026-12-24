"""Statistics for the paper. Usage: python analyze_v3.py [paper_results_v3.csv]   -> writes paper_stats.md and prints it."""
import sys, numpy as np, pandas as pd
from scipy import stats
f = sys.argv[1] if len(sys.argv) > 1 else "paper_results_v3.csv"
d = pd.read_csv(f); out = []
# a (dataset, model) cell counts as a failed training only if MOST of its repeats are below 0.5 accuracy (e.g. XCS on yeast);
# single bad repeats on hard datasets (glass, vehicle) are real results and are kept
frac = d[d.method == "aps"].groupby(["dataset", "model"]).accuracy.apply(lambda x: (x < 0.5).mean())
failed = [k for k, v in frac.items() if v >= 0.9]
bad = d.set_index(["dataset", "model"]).index.isin(failed)
if failed: out.append(f"_Excluded cells (training failed in at least 90% of repeats): {failed}_")
d = d[~bad]
OLD = ["breast_cancer", "wine", "iris", "dermatology", "vertebral", "ctg_nsp"]
BASE = ["LR", "SVM", "RF", "MLP"]          # kNN left out of the baseline mean: tied probabilities distort the standard score
se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
def wil(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return stats.wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan
def sec(t): out.append(f"\n### {t}\n")
def tab(cols, rows):
    out.append("| " + " | ".join(cols) + " |"); out.append("|" + "---|" * len(cols))
    for r in rows: out.append("| " + " | ".join(map(str, r)) + " |")
datasets = list(dict.fromkeys(d.dataset)); out.append(f"Datasets ({len(datasets)}): {', '.join(datasets)}; repeats per cell: {int(d.groupby(['dataset','model']).seed.nunique().median())}")
# S1 coverage validity
a = d[d.method == "aps"].groupby(["dataset", "model"]).coverage.mean().unstack()
sec("S1. Average coverage with APS (target 0.90): does the guarantee hold on average?")
tab(["model", "mean over datasets", "min", "max"], [[m, f"{a[m].mean():.3f}", f"{a[m].min():.3f}", f"{a[m].max():.3f}"] for m in a.columns])
# S2 APS vs standard score on hard cases, per model
sec("S2. Hard-case coverage (20% least confident): standard score vs APS, paired over datasets")
rows = []
for m in d.model.unique():
    g = d[d.model == m].groupby(["dataset", "method"]).cov_lc20.mean().unstack()
    diff = (g["aps"] - g["std"]).values
    rows.append([m, f"{g['std'].mean():.3f}", f"{g['aps'].mean():.3f}", f"{(diff>0).sum()}/{len(diff)}", f"{wil(diff):.4f}"])
tab(["model", "standard", "APS", "datasets where APS better", "Wilcoxon p"], rows)
# S3 rule models vs standard models (standard score, hard cases)
sec("S3. Rule models vs average of LR, SVM, RF, MLP: hard-case coverage with the standard score (positive = rule model covers more)")
std = d[d.method == "std"].pivot_table(index=["dataset", "seed"], columns="model", values="cov_lc20")
rows = []
for r in ["UCS", "XCS"]:
    per = {}
    for ds in datasets:
        if ds not in std.index.get_level_values(0) or r not in std.columns: continue
        t = std.loc[ds]; x = (t[r] - t[BASE].mean(axis=1)).dropna()
        if len(x): per[ds] = (x.mean(), se(x))
    v = np.array([p[0] for p in per.values()])
    rows.append([r, len(v), f"{v.mean():+.3f}", f"{(v>0).sum()}/{len(v)}", f"{wil(v):.4f}", "; ".join(f"{k} {p[0]:+.2f}±{p[1]:.2f}" for k, p in per.items())])
tab(["model", "datasets", "mean difference", "datasets > 0", "Wilcoxon p", "per dataset"], rows)
# S4 list size ranking with APS
sec("S4. Average list size with APS: average rank over datasets (1 = shortest) and Friedman test")
sz = d[d.method == "aps"].groupby(["dataset", "model"])["size"].mean().unstack().dropna(axis=1)
full = sz.dropna(); rk = full.rank(axis=1)
fr = stats.friedmanchisquare(*[full[c] for c in full.columns]) if full.shape[0] >= 3 and full.shape[1] >= 3 else None
tab(["model", "average rank", "mean size"], [[c, f"{rk[c].mean():.2f}", f"{full[c].mean():.2f}"] for c in rk.mean().sort_values().index])
out.append(f"\nModels compared: {list(full.columns)} on {len(full)} datasets. Friedman p = {fr.pvalue:.4g}" if fr else "\nNot enough complete datasets for Friedman.")
# S5 variants vs APS for UCS
sec("S5. UCS variants minus APS (negative size = shorter lists). 'old' = 6 datasets used to choose c = 0.1; 'new' = out-of-sample")
rows = []
for meth in ["raps", "es_aps", "es_aps_lo", "es_aps_hi"]:
    for grp, names in (("old", OLD), ("new", [x for x in datasets if x not in OLD]), ("all", datasets)):
        sd, cd, hd = [], [], []
        for ds in names:
            u = d[(d.dataset == ds) & (d.model == "UCS")]
            A, B = u[u.method == "aps"].set_index("seed"), u[u.method == meth].set_index("seed")
            if len(B) == 0: continue
            sd.append((B["size"] - A["size"]).mean()); cd.append((B.coverage - A.coverage).mean()); hd.append((B.cov_lc20 - A.cov_lc20).mean())
        if len(sd): rows.append([meth, grp, len(sd), f"{np.mean(sd):+.3f}", f"{(np.array(sd)<0).sum()}/{len(sd)}", f"{wil(sd):.4f}", f"{np.mean(cd):+.3f}", f"{np.mean(hd):+.3f}"])
tab(["variant", "datasets", "n", "mean size diff", "shorter on", "Wilcoxon p (size)", "coverage diff", "hard-case cov. diff"], rows)
# S6 accuracy and size: rule models vs baselines
sec("S6. Rule models vs best baseline: accuracy and APS list size, mean over datasets")
acc = d[d.method == "aps"].groupby(["dataset", "model"]).accuracy.mean().unstack()
tab(["model", "mean accuracy", "mean APS size"], [[m, f"{acc[m].mean():.3f}", f"{d[(d.method=='aps')&(d.model==m)].groupby('dataset')['size'].mean().mean():.2f}"] for m in acc.columns])
open("paper_stats.md", "w").write("\n".join(out)); print("\n".join(out))
