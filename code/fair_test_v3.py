"""FAIR TEST: does ES-APS give shorter lists than APS when both have the SAME coverage?
Put in the same folder as the v3 files (more_datasets.py, rs_test_all.py, ucs_conformal_v2.py).
Run:  python fair_test_v3.py 15            (all 12 datasets)
"""
import sys, numpy as np, pandas as pd
from ucs_conformal_v2 import *
from rs_test_all import aps_from_P, es_aps
from more_datasets import get_new_datasets
ITERS = {"dermatology": 10000, "ctg_nsp": 5000, "yeast": 5000, "segmentation": 5000}   # same as paper_experiment_v3.py
ALPHAS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25]   # the AIM is varied: lower aim -> shorter lists
C_ES = 0.1                                                    # strength of the imaginary votes
def run_one(name, seed, X, y, ntr, nca):
    iters = ITERS.get(name, 2000)
    rng = np.random.RandomState(seed); K = len(np.unique(y))
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAX_TEST:
        keep = rng.choice(len(yt), MAX_TEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vtr, Vc, Vt = votes(m, Xtr), votes(m, Xc), votes(m, Xt); T = np.median(Vtr.sum(1))
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); conflict = share(Vt).max(1) < CONFLICT
    S = {"APS": (aps_from_P(share(Vc), Uc), aps_from_P(share(Vt), Ut)),
         "ES-APS": (es_aps(Vc, Uc, T, C_ES), es_aps(Vt, Ut, T, C_ES))}
    rows = []
    for meth, (Sc, St) in S.items():
        for a in ALPHAS:
            r = metrics(make_sets(Sc, yc, St, a), yt, K, conflict)
            rows.append(dict(dataset=name, seed=seed, method=meth, alpha=a, coverage=r["coverage"],
                             cov_conflict=r["cov_conflict"], size=r["size"]))
    return rows
def analyse(df, B=500, seed=0):
    rng = np.random.RandomState(seed); out = []
    for d, g in df.groupby("dataset", sort=False):
        seeds = g.seed.unique(); n = len(seeds)
        tab = g.groupby(["method", "alpha", "seed"])[["coverage", "cov_conflict", "size"]].mean()
        def one(sel):
            aps = tab.loc["APS"].reset_index(); es = tab.loc["ES-APS"].reset_index()
            aps = aps[aps.seed.isin(sel)] if not isinstance(sel, list) else pd.concat([aps[aps.seed == s] for s in sel])
            es = es[es.seed.isin(sel)] if not isinstance(sel, list) else pd.concat([es[es.seed == s] for s in sel])
            ca = aps.groupby("alpha")[["coverage", "cov_conflict", "size"]].mean().sort_values("coverage")
            ce = es[es.alpha == 0.10][["coverage", "cov_conflict", "size"]].mean()
            tgt = ce["coverage"]
            size_m = np.interp(tgt, ca["coverage"], ca["size"]); conf_m = np.interp(tgt, ca["coverage"], ca["cov_conflict"])
            a10 = ca.loc[0.10] if 0.10 in ca.index else None
            return tgt, ce["size"], size_m, ce["cov_conflict"], conf_m
        base = one(list(seeds))
        boots = np.array([one([int(s) for s in rng.choice(seeds, n)])[1:] for _ in range(B)])
        dsize = boots[:, 0] - boots[:, 1]; dconf = boots[:, 2] - boots[:, 3]
        a10 = g[(g.method == "APS") & (g.alpha == 0.10)][["coverage", "size"]].mean()
        verdict = "ES-APS shorter" if dsize.mean() < -2 * dsize.std() else ("ES-APS longer" if dsize.mean() > 2 * dsize.std() else "NO clear difference")
        out.append(dict(dataset=d, coverage_matched=round(base[0], 3), APS_at_matched_cov=round(base[2], 3), ES_size=round(base[1], 3),
                        size_diff_ES_minus_APS=f"{dsize.mean():+.3f}+-{dsize.std():.3f}",
                        conflict_cov_diff=f"{dconf.mean():+.3f}+-{dconf.std():.3f}", verdict=verdict))
    return pd.DataFrame(out)
if __name__ == "__main__":
    n = int(sys.argv[1]); only = sys.argv[2:]; rows = []
    allds = {k: v for k, v in get_datasets().items() if k != "breast_tissue"}; allds.update(get_new_datasets())
    for name, (X, y, ntr, nca) in allds.items():
        if only and name not in only: continue
        print(name, flush=True)
        for s in range(n): rows += run_one(name, s, X, y, ntr, nca)
    df = pd.DataFrame(rows); df.to_csv("fair_results_v3.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nAPS asked for the SAME coverage as ES-APS (alpha=0.10), by interpolation. Negative size difference = ES-APS shorter.")
    print(analyse(df).to_string(index=False))
