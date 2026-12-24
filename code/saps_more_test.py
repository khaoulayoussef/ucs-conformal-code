"""Larger SAPS settings (and SAPS combined with deferral by conflict).  Usage: python saps_more_test.py SEEDS [--extra] [dataset ...]
Needs defer_saps_test.py in the same folder. Resumable; writes saps_more_results.csv.
For each model: aps (reference), saps with lambda in {0.5, 1, 2, 5}, and the same scores after deferring the 40% most conflicting cases."""
import sys, os, time, numpy as np, pandas as pd
import defer_saps_test as D
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share
from sklearn.model_selection import train_test_split
from rs_test_all import aps_from_P
OUT = "saps_more_results.csv"; LAMS = (0.5, 1.0, 2.0, 5.0); F = 0.4

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rows = []
    for name in models:
        Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt); confc, conft = 1 - Pc.max(1), 1 - Pt.max(1); tau = np.quantile(confc, 1 - F)
        allc, allt = np.ones(len(yc), bool), np.ones(len(yt), bool); keepc, keept = confc <= tau, conft <= tau
        variants = [("aps", 0.0, aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))] + [("saps", lam, D.saps_scores(Pc, Uc, lam), D.saps_scores(Pt, Ut, lam)) for lam in LAMS]
        for kind, par, Sc, St in variants:
            for dtag, mc, mt in (("none", allc, allt), ("defer40", keepc, keept)):
                if mc.sum() < 10 or mt.sum() < 5: continue
                rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, param=par, deferral=dtag, n_classes=K, frac_kept=mt.mean(),
                                 **D.metrics(D.class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}; done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in D.MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
