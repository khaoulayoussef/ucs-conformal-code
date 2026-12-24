"""Distribution of prediction-set sizes (0, 1, 2, 3 or more labels).
Usage: python size_dist_test.py SEEDS [dataset ...]      (resumable; writes size_dist_results.csv)
Needs defer_saps_test.py in the same folder. Models: UCS, XCS, RF, GB. Settings: APS and SAPS (lambda=1), without deferral.
Also records, for sets with one label, how many are correct."""
import sys, os, time, numpy as np, pandas as pd
import defer_saps_test as D
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share
from sklearn.model_selection import train_test_split
from rs_test_all import aps_from_P
OUT = "size_dist_results.csv"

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
        Pc, Pt = share(Vc), share(Vt); allc = np.ones(len(yc), bool); allt = np.ones(len(yt), bool)
        for kind, Sc, St in (("aps", aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)),
                             ("saps", D.saps_scores(Pc, Uc, 1.0), D.saps_scores(Pt, Ut, 1.0))):
            sets = D.class_sets(Sc, yc, St, allc, allt); sz = sets.sum(1); hit = sets[np.arange(len(yt)), yt]
            rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, n_classes=K, n_test=len(yt),
                             s0=(sz == 0).mean(), s1=(sz == 1).mean(), s2=(sz == 2).mean(), s3p=(sz >= 3).mean(),
                             size=sz.mean(), coverage=hit.mean(),
                             acc_s1=(hit[sz == 1].mean() if (sz == 1).any() else np.nan),
                             cov_s2=(hit[sz == 2].mean() if (sz == 2).any() else np.nan),
                             cov_s3p=(hit[sz >= 3].mean() if (sz >= 3).any() else np.nan)))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in D.MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
