"""Answers reviewer remark M6: class-wise thresholds against ONE marginal threshold, with the number of calibration cases per class.
For each dataset, seed and model it builds the sets twice from the same APS scores: (a) class-wise thresholds (the method of the paper), (b) one marginal threshold
(corrected 1-alpha quantile of the calibration scores of the true labels, all classes pooled).  Reports coverage, mean set size, class-conditional coverage
(smallest coverage over classes with at least 5 test cases), smallest calibration count per class, and the number of classes with fewer than 9 calibration cases
(with alpha = 0.1 such a class cannot get a finite threshold: ceil((n+1)*0.9) > n).
Usage: python marginal_test.py SEEDS [--demo] [dataset ...]       (resumable; writes marginal_results.csv)   Default: all six rule-based datasets of real_rules_test.py.
Models: UCS_oh (one-hot, nu=10, N=1000, the iterations of real_rules_test.py) and RF_tuned_oh (3-fold CV grid).  Same splits as onehot_test.py."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sens_test import votes
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P
from defer_saps_test import class_sets
import real_rules_test as RR
from onehot_test import onehot
OUT = "marginal_results.csv"; DEMO = "--demo" in sys.argv; MAXTEST = 1000; ALPHA = 0.1

def qhat(s, a):
    n = len(s)
    return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def evaluate(Sc, yc, St, yt, K):
    out = {}
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool)
    for tag, sets in (("classwise", class_sets(Sc, yc, St, mc, mt)), ("marginal", St <= qhat(Sc[np.arange(len(yc)), yc], ALPHA))):
        hit = sets[np.arange(len(yt)), yt]
        cc = [hit[yt == c].mean() for c in range(K) if (yt == c).sum() >= 5]
        out[tag] = dict(coverage=hit.mean(), size=sets.sum(1).mean(), empty=(sets.sum(1) == 0).mean(), class_cov_min=min(cc) if cc else np.nan)
    return out

def run(key, seed):
    nm, ver, n, p, ntr, nca, iters = RR.DS[key]; X0, y = RR.load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    if DEMO: iters = 1000
    idx = np.arange(len(y)); Itr, Ir, ytr, yr = train_test_split(idx, y, train_size=ntr, stratify=y, random_state=seed)
    Ic, It, yc, yt = train_test_split(Ir, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); It, yt = It[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); X = onehot(X0); Xtr, Xc, Xt = X[Itr], X[Ic], X[It]
    calcnt = np.bincount(yc, minlength=K); rows = []
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=1000, nu=10, random_state=seed).fit(Xtr, ytr)
    Pc, Pt = share(votes(m, Xc)), share(votes(m, Xt)); cands = [("UCS_oh", Pc, Pt)]
    rf = GridSearchCV(RandomForestClassifier(300, random_state=seed), {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}, cv=3, n_jobs=1).fit(Xtr, ytr)
    cands.append(("RF_tuned_oh", rf.predict_proba(Xc), rf.predict_proba(Xt)))
    for name, pc, pt in cands:
        res = evaluate(aps_from_P(pc, Uc), yc, aps_from_P(pt, Ut), yt, K)
        for tag, r in res.items():
            rows.append(dict(dataset=key, seed=seed, model=name, threshold=tag, n_classes=K, min_cal_per_class=int(calcnt.min()),
                             classes_lt9_cal=int((calcnt < 9).sum()), **r))
    return rows

if __name__ == "__main__":
    if "--selftest" in sys.argv:      # checks the threshold logic on synthetic scores (no data needed)
        r = np.random.RandomState(0); K = 3; yc = r.choice(K, 400, p=[.8, .15, .05]); yt = r.choice(K, 2000, p=[.8, .15, .05])
        Sc = r.rand(400, K); Sc[np.arange(400), yc] *= 0.5; St = r.rand(2000, K); St[np.arange(2000), yt] *= 0.5
        print(pd.DataFrame(evaluate(Sc, yc, St, yt, K)).round(3)); sys.exit()
    n = int(sys.argv[1]); wanted = [a for a in sys.argv[2:] if not a.startswith("--")] or list(RR.DS); done = set()
    if DEMO: OUT = "marginal_results_demo.csv"
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for key in wanted:
        for seed in range(n):
            if (key, seed) in done: continue
            t = time.time()
            try: rows = run(key, seed)
            except Exception as e: print(f"!! {key} seed {seed}: {str(e)[:200]}", flush=True); break
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{key} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); print(o.groupby(["dataset", "model", "threshold"])[["coverage", "size", "class_cov_min", "min_cal_per_class", "classes_lt9_cal"]].mean().round(3).to_string())
