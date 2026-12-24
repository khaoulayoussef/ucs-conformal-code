"""Tests two new ideas for UCS conformal sets against APS and ES-APS(c=0.1).
 1) ES-APS-auto : the smoothing strength c is chosen on the calibration data (no hand-set c).
 2) ENS-*       : M independent UCS populations (different seeds) pool their votes first; then APS / ES-APS.
Usage: python new_idea_test.py SEEDS [M] [dataset ...]   e.g.  python new_idea_test.py 15 5      -> writes new_idea_results.csv and prints a summary"""
import sys, random, numpy as np, pandas as pd
from ucs_conformal_v2 import *
from rs_test_all import aps_from_P, es_aps
from more_datasets import get_new_datasets
ALPHAS = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25); ALPHA = 0.1; GRID = (0.03, 0.1, 0.3, 1.0)
def fit_votes(seed, Xtr, ytr, Xs, iters):
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    return [votes(m, X) for X in Xs]
def pick_c(Vc, yc, U, T, rng):
    """choose c by splitting the calibration set in two halves: sets built on half A, mean size measured on half B (and the reverse)."""
    n = len(yc); idx = rng.permutation(n); A, B = idx[: n // 2], idx[n // 2:]; best, bs = GRID[0], 1e9
    for c in GRID:
        S = es_aps(Vc, U, T, c); tot = 0
        for P_, Q_ in ((A, B), (B, A)):
            tot += make_sets(S[P_], yc[P_], S[Q_], ALPHA).sum(1).mean()
        if tot < bs: best, bs = c, tot
    return best
def one(name, seed, X, y, ntr, nca, M, iters):
    K = len(np.unique(y)); rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); out = {}
    runs = [fit_votes(seed * 100 + j, Xtr, ytr, [Xtr, Xc, Xt], iters) for j in range(M)]
    Vtr, Vc, Vt = runs[0]; T = np.median(Vtr.sum(1))
    Ec, Et = sum(r[1] for r in runs), sum(r[2] for r in runs); ET = np.median(sum(r[0] for r in runs).sum(1))
    conflict = share(Vt).max(1) < CONFLICT; conflictE = share(Et).max(1) < CONFLICT
    c_auto = pick_c(Vc, yc, Uc, T, rng); cE_auto = pick_c(Ec, yc, Uc, ET, rng)
    cfg = {"aps": (aps_from_P(share(Vc), Uc), aps_from_P(share(Vt), Ut), conflict, Vt),
           "es_aps": (es_aps(Vc, Uc, T, .1), es_aps(Vt, Ut, T, .1), conflict, Vt),
           "es_aps_auto": (es_aps(Vc, Uc, T, c_auto), es_aps(Vt, Ut, T, c_auto), conflict, Vt),
           "ens_aps": (aps_from_P(share(Ec), Uc), aps_from_P(share(Et), Ut), conflictE, Et),
           "ens_es_aps": (es_aps(Ec, Uc, ET, .1), es_aps(Et, Ut, ET, .1), conflictE, Et),
           "ens_es_aps_auto": (es_aps(Ec, Uc, ET, cE_auto), es_aps(Et, Ut, ET, cE_auto), conflictE, Et)}
    rows = []
    for k, (Sc, St, cf, V) in cfg.items():
        P = share(V); lc = P.max(1) <= np.quantile(P.max(1), .2)
        for al in ALPHAS:                      # alpha sweep -> sizes can be compared at equal coverage afterwards
            sets = make_sets(Sc, yc, St, al); hit = sets[np.arange(len(yt)), yt]
            rows.append(dict(dataset=name, seed=seed, method=k, alpha=al, acc=(P.argmax(1) == yt).mean(), c=(c_auto if k == "es_aps_auto" else cE_auto if k == "ens_es_aps_auto" else np.nan),
                             cov_lc20=hit[lc].mean(), **metrics(sets, yt, K, cf)))
    return rows
if __name__ == "__main__":
    n = int(sys.argv[1]); M = int(sys.argv[2]) if len(sys.argv) > 2 else 5; rows = []
    ds = {k: v for k, v in get_datasets().items() if k != "breast_tissue"}; ds.update(get_new_datasets(include_digits=False))
    if len(sys.argv) > 3: ds = {k: v for k, v in ds.items() if k in sys.argv[3:]}
    ITERS = {"dermatology": 10000, "ctg_nsp": 5000, "segmentation": 5000, "yeast": 5000}
    for name, (X, y, ntr, nca) in ds.items():
        for s in range(n):
            rows += one(name, s, X, y, ntr, nca, M, ITERS.get(name, 2000)); print(name, s, flush=True)
    df = pd.DataFrame(rows); df.to_csv("new_idea_results.csv", index=False)
    pd.set_option("display.width", 200)
    print("saved new_idea_results.csv  -> now run: python analyze_new.py")
