"""Multiplexer problems with TUNED baselines (answers reviewer remark M3: baselines were untuned).
Usage:  python mux_tuned.py SEEDS [--demo]        (resumable; writes mux_tuned.csv)
Same problems, same seeds and same random draws as mux_test.py (train 1000, calibration 500, test 1000; 6/11/20 bits, noise 0 and 0.1),
so the rows can be paired with mux_results.csv by (bits, noise, seed).  UCS is NOT rerun: its rows stay in mux_results.csv.
Models: RF_tuned and GB_tuned, tuned by 3-fold cross-validation on the TRAINING set only (the calibration and test sets are not used).
  RF grid: max_features {sqrt, 0.5, 1.0} x min_samples_leaf {1, 3, 10} x max_depth {None, 8}   (300 trees)
  GB grid: n_estimators {100, 300} x max_depth {2, 4}   (learning rate 0.1)
Scores: APS, class-wise thresholds, alpha 0.1, same metrics as mux_test.py."""
import sys, os, time, random, numpy as np, pandas as pd
from sens_test import hard_mask
from rs_test_all import aps_from_P
from defer_saps_test import class_sets
from combined_test import metrics
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
OUT = "mux_tuned.csv"
CONF = [(2, 0.0), (3, 0.0), (4, 0.0), (2, 0.1), (3, 0.1), (4, 0.1)]   # (k, noise)

def mux(n, k, rng, noise):
    L = k + 2 ** k; X = rng.randint(0, 2, (n, L)); idx = X[:, :k] @ (2 ** np.arange(k - 1, -1, -1)); y = X[np.arange(n), k + idx]
    if noise > 0: y = np.where(rng.rand(n) < noise, 1 - y, y)
    return X.astype(float), y.astype(int)

def tuned_models(seed):
    rf = GridSearchCV(RandomForestClassifier(300, random_state=seed),
                      {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}, cv=3, n_jobs=-1)
    gb = GridSearchCV(GradientBoostingClassifier(random_state=seed, learning_rate=0.1),
                      {"n_estimators": [100, 300], "max_depth": [2, 4]}, cv=3, n_jobs=-1)
    return [("RF_tuned", rf), ("GB_tuned", gb)]

def run(k, noise, seed):
    rng = np.random.RandomState(seed)      # same order of draws as mux_test.py -> identical data and tie-break values
    Xtr, ytr = mux(1000, k, rng, noise); Xc, yc = mux(500, k, rng, noise); Xt, yt = mux(1000, k, rng, noise)
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(Xtr, ytr, Xt, yt, 10, seed)
    random.seed(seed); np.random.seed(seed)
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for name, mod in tuned_models(seed):
        mod.fit(Xtr, ytr); pc, pt = mod.predict_proba(Xc), mod.predict_proba(Xt)
        sets = class_sets(aps_from_P(pc, Uc), yc, aps_from_P(pt, Ut), mc, mt); r = metrics(sets, yt, pt, hard)
        conf = pt.max(1); hm = np.zeros(len(yt), bool); hm[np.argsort(conf, kind="stable")[: int(np.ceil(0.2 * len(yt)))]] = True
        r.update(cov_hard_model=sets[np.arange(len(yt)), yt][hm].mean(), model=name + "_aps", bits=k + 2 ** k, noise=noise, seed=seed,
                 best_params=str(mod.best_params_).replace(",", ";"))
        rows.append(r)
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.bits, o.noise, o.seed))
    for k, noise in (CONF[:2] if "--demo" in sys.argv else CONF):
        for seed in range(n):
            if (k + 2 ** k, noise, seed) in done: continue
            t = time.time(); rows = run(k, noise, seed)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{k + 2 ** k}-bit noise {noise} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    o = pd.read_csv(OUT)
    print(o.groupby(["bits", "noise", "model"])[["accuracy_kept", "coverage", "size", "share_single", "cov_hard_model"]].mean().round(3).to_string())
