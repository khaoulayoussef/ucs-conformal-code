"""CONTROL for the ensemble idea: is the gain only 'more compute'?  All methods use ES-APS (c=0.1), alpha sweep, same splits.
 single      : 1 UCS population, normal iterations, N=500          (the paper's UCS)
 single_5x_it: 1 UCS population, 5x iterations, N=500             (same training compute as the ensemble)
 single_N2500: 1 UCS population, normal iterations, N=2500        (same total number of rules as the ensemble)
 ens5        : 5 independent UCS populations, votes pooled         (the new method)
Usage: python control_test.py SEEDS [dataset ...]   e.g.  python control_test.py 15       -> control_results.csv  (resumable: rerun to continue)"""
import sys, os, time, random, numpy as np, pandas as pd
from ucs_conformal_v2 import *
from rs_test_all import aps_from_P, es_aps
from more_datasets import get_new_datasets
ALPHAS = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25); OUT = "control_results.csv"
ITERS = {"dermatology": 10000, "ctg_nsp": 5000, "segmentation": 5000, "yeast": 5000}
def fit_votes(seed, Xtr, ytr, Xs, iters, N):
    random.seed(seed); np.random.seed(seed); t = time.time()
    m = ExSTraCS(learning_iterations=iters, N=N, nu=1, random_state=seed).fit(Xtr, ytr)
    return [votes(m, X) for X in Xs], time.time() - t
def one(name, seed, X, y, ntr, nca):
    K = len(np.unique(y)); rng = np.random.RandomState(seed); it = ITERS.get(name, 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); V = {}
    V["single"], t1 = fit_votes(seed * 100, Xtr, ytr, [Xtr, Xc, Xt], it, 500)
    V["single_5x_it"], t2 = fit_votes(seed * 100, Xtr, ytr, [Xtr, Xc, Xt], 5 * it, 500)
    V["single_N2500"], t3 = fit_votes(seed * 100, Xtr, ytr, [Xtr, Xc, Xt], it, 2500)
    runs = [fit_votes(seed * 100 + j, Xtr, ytr, [Xtr, Xc, Xt], it, 500) for j in range(5)]
    V["ens5"] = [sum(r[0][i] for r in runs) for i in range(3)]; fit = dict(single=t1, single_5x_it=t2, single_N2500=t3, ens5=sum(r[1] for r in runs)); rows = []
    for k, (Vtr, Vc, Vt) in V.items():
        T = np.median(Vtr.sum(1)); Sc, St = es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1)
        P = share(Vt); lc = P.max(1) <= np.quantile(P.max(1), .2); conflict = P.max(1) < CONFLICT
        for al in ALPHAS:
            sets = make_sets(Sc, yc, St, al); hit = sets[np.arange(len(yt)), yt]
            rows.append(dict(dataset=name, seed=seed, method=k, alpha=al, acc=(P.argmax(1) == yt).mean(), fit_s=fit[k], cov_lc20=hit[lc].mean(), **metrics(sets, yt, K, conflict)))
    return rows
if __name__ == "__main__":
    n = int(sys.argv[1]); ds = {k: v for k, v in get_datasets().items() if k != "breast_tissue"}; ds.update(get_new_datasets(include_digits=False))
    if len(sys.argv) > 2: ds = {k: v for k, v in ds.items() if k in sys.argv[2:]}
    done = set(zip(*[pd.read_csv(OUT)[c] for c in ("dataset", "seed")])) if os.path.exists(OUT) else set()
    for name, (X, y, ntr, nca) in ds.items():
        for s in range(n):
            if (name, s) in done: continue
            t = time.time(); rows = one(name, s, X, y, ntr, nca)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False); print(name, s, f"{time.time()-t:.0f}s", flush=True)
    print("done -> now run: python analyze_control.py")
