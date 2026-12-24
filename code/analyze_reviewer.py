"""Summaries for the reviewer round. Usage: python analyze_reviewer.py [reviewer_results.csv]
Prints 4 tables (and saves them as reviewer_table_*.csv):
 1  independent hard cases: coverage standard score vs APS, per model, default settings   (answers 'circular hard cases')
 2  same with TUNED models                                                                 (answers 'untuned baselines')
 3  APS set size / accuracy of tuned models + Friedman test                                (UCS against GB, DT, RIPPER too)
 4  the same as table 1 on the 8 extra datasets only (if present)                          (answers 'few datasets')
A (dataset, model, tuning) cell is excluded if at least 90% of its repeats have accuracy < 0.5 (training failed)."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
args = [a for a in sys.argv[1:] if not a.startswith("--")]; SENS = "--sensitivity" in sys.argv
f = args[0] if args else "reviewer_results.csv"; d = pd.read_csv(f)
try:
    from more_datasets2 import EXTRA; EXTRA_NAMES = set(EXTRA) | {"maternal", "student"}
except Exception: EXTRA_NAMES = set()
fail = d.groupby(["dataset", "model", "tuning"]).accuracy.apply(lambda a: (a < 0.5).mean() >= 0.9)
bad = {k for k in fail[fail].index if SENS or k[0] not in EXTRA_NAMES}; d = d[[(a, b, c) not in bad for a, b, c in zip(d.dataset, d.model, d.tuning)]]
if bad: print("excluded (training failed):", sorted(bad))
M = ["coverage", "cov_lc20", "cov_hard_knn", "wsc", "ssc", "size", "accuracy"]
DS = d.groupby(["dataset", "model", "tuning", "method"])[M].mean().reset_index()      # mean over repeats, one row per dataset
def pval(a, b):
    try: return wilcoxon(a, b).pvalue
    except Exception: return np.nan
def gain_table(ds, tuning, metrics=("cov_hard_knn", "wsc", "ssc")):
    rows = []
    for m in sorted(ds.model.unique()):
        s = ds[(ds.model == m) & (ds.tuning == tuning) & (ds.method == "std")].set_index("dataset"); a = ds[(ds.model == m) & (ds.tuning == tuning) & (ds.method == "aps")].set_index("dataset")
        c = s.index.intersection(a.index)
        if len(c) < 3: continue
        r = dict(model=m, n_datasets=len(c))
        for k in metrics: r[f"{k}_std"] = s.loc[c, k].mean(); r[f"{k}_aps"] = a.loc[c, k].mean(); r[f"{k}_wins"] = f"{int((a.loc[c, k] > s.loc[c, k]).sum())}/{len(c)}"; r[f"{k}_p"] = pval(a.loc[c, k], s.loc[c, k])
        rows.append(r)
    return pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
orig = DS[~DS.dataset.isin(EXTRA_NAMES)]
for i, (title, ds, tun) in enumerate([("TABLE 1  independent hard cases, DEFAULT settings, original datasets", orig, "default"),
                                       ("TABLE 2  independent hard cases, TUNED models, original datasets", orig, "tuned")], 1):
    t = gain_table(ds, tun); print(f"\n{title}\n(cov_hard_knn = coverage on the 20% cases whose neighbours disagree most; wsc = worst-slice coverage; ssc = worst size-group coverage; target 0.90)"); print(t.to_string(index=False)); t.to_csv(f"reviewer_table_{i}.csv", index=False)
# UCS: ES-APS against APS on the independent measures
u = orig[(orig.model == "UCS") & (orig.tuning == "default")]
if (u.method == "es_aps").any():
    a = u[u.method == "aps"].set_index("dataset"); e = u[u.method == "es_aps"].set_index("dataset"); c = a.index.intersection(e.index)
    print(f"\nUCS ES-APS vs APS (default): hard-knn coverage {e.loc[c,'cov_hard_knn'].mean():.3f} vs {a.loc[c,'cov_hard_knn'].mean():.3f}; size {e.loc[c,'size'].mean():.3f} vs {a.loc[c,'size'].mean():.3f}; shorter on {int((e.loc[c,'size']<a.loc[c,'size']).sum())}/{len(c)}")
# table 3: sizes of tuned models under APS
for tun in ("tuned", "default"):
    t = orig[(orig.method == "aps") & (orig.tuning == tun)].pivot(index="dataset", columns="model", values="size").dropna(axis=0)
    if len(t) >= 4 and t.shape[1] >= 3:
        fr = friedmanchisquare(*[t[c] for c in t.columns]).pvalue; rk = t.rank(axis=1).mean().sort_values()
        print(f"\nTABLE 3 ({tun})  APS set size, mean over {len(t)} datasets (complete cases); Friedman p = {fr:.2g}\n mean rank (1 = smallest sets):", ", ".join(f"{k} {v:.2f}" for k, v in rk.items()))
        acc = orig[(orig.method == "aps") & (orig.tuning == tun)].groupby("model")[["accuracy", "size", "coverage"]].mean(); print(acc.to_string()); acc.to_csv(f"reviewer_table_3_{tun}.csv")
# tuned vs default: does tuning remove the hard-case problem? (standard score)
x = orig[(orig.method == "std")].pivot_table(index=["dataset", "model"], columns="tuning", values="cov_hard_knn").dropna()
if x.shape[1] == 2: print("\nstandard-score hard-knn coverage, tuned minus default (mean over datasets):", x.groupby("model").apply(lambda g: (g["tuned"] - g["default"]).mean()).round(3).to_dict())
if EXTRA_NAMES & set(DS.dataset):
    ex = DS[DS.dataset.isin(EXTRA_NAMES)]; t = gain_table(ex, "default", ("cov_hard_knn", "wsc", "cov_lc20")); print("\nTABLE 4  the 8 EXTRA datasets only, default settings"); print(t.to_string(index=False)); t.to_csv("reviewer_table_4.csv", index=False)
    print(ex[(ex.method == "aps") & (ex.tuning == "default")].pivot(index="dataset", columns="model", values="size").round(2).to_string())
