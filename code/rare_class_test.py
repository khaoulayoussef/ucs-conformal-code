"""Rare classes: pooled and clustered class thresholds (idea of clustered conformal prediction, Ding et al., NeurIPS 2023).
Usage: python rare_class_test.py SEEDS [--demo] [dataset ...]       (resumable; writes rare_class_results.csv)
       python rare_class_test.py --selftest                          (checks the threshold logic on synthetic scores, no data needed)
Default datasets: the six rule-based datasets of real_rules_test.py (car, monks1, monks2, monks3, tictactoe, krkp).  Same splits and models as marginal_test.py
(UCS_oh: one-hot, nu = 10, N = 1000; RF_tuned_oh: 3-fold CV grid).

Problem. With alpha = 0.1 a class needs at least 9 calibration cases to get a finite threshold, and a threshold from 10 to 30 cases is very noisy.
Methods built from the SAME APS scores and the SAME calibration cases:
   marginal   one threshold for all cases
   classwise  one threshold per true class (the method of the paper)
   pooled     classes with fewer than RARE calibration cases share ONE threshold (their scores are pooled); the other classes keep their own
   clustered  classes with fewer than RARE calibration cases are split into two clusters by k-means on the quantiles (0.5, 0.7, 0.9) of their scores
              (only if there are at least 4 such classes; otherwise it equals pooled); each cluster has one threshold
Guarantee: pooled and clustered give coverage for each class group, not for each rare class one by one.  The question is whether this keeps the worst-class
coverage (and rare-class coverage) as high as classwise at shorter sets.
Reported per method: overall coverage, mean set size, coverage of the cases whose true class is rare, worst-class coverage (classes with >= 5 test cases),
number of rare classes, smallest calibration count per class."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ALPHA = 0.1; RARE = 30; QS = (0.5, 0.7, 0.9); MAXTEST = 1000; OUT = "rare_class_results.csv"; DEMO = "--demo" in sys.argv

def qhat(s, a):
    n = len(s)
    return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def class_groups(s, yc, K, method, seed=0):
    """returns an integer group id for each class (classes sharing an id share a threshold); -1 = marginal"""
    cnt = np.bincount(yc, minlength=K)
    if method == "marginal": return np.full(K, -1)
    g = np.arange(K)
    if method == "classwise": return g
    rare = [c for c in range(K) if cnt[c] < RARE]
    if len(rare) < 2: return g                                           # nothing to pool
    if method == "pooled" or len(rare) < 4:
        g[rare] = K; return g
    from sklearn.cluster import KMeans
    emb = np.array([np.quantile(s[yc == c], QS) if cnt[c] > 0 else np.full(len(QS), np.nan) for c in rare])
    emb = np.where(np.isnan(emb), np.nanmean(emb, 0), emb)
    lab = KMeans(2, n_init=10, random_state=seed).fit_predict(emb); g[rare] = K + lab; return g

def build_sets(Sc, yc, St, method, K, seed=0):
    s = Sc[np.arange(len(yc)), yc]; gid = class_groups(s, yc, K, method, seed); allq = qhat(s, ALPHA); q = np.empty(K)
    for c in range(K):
        if gid[c] == -1: q[c] = allq; continue
        members = np.where(gid == gid[c])[0]; mask = np.isin(yc, members)
        q[c] = qhat(s[mask], ALPHA) if mask.sum() else allq
    return St <= q[None, :]

def evaluate(Sc, yc, St, yt, K, seed=0):
    cnt = np.bincount(yc, minlength=K); rare = np.where(cnt < RARE)[0]; out = {}
    for method in ("marginal", "classwise", "pooled", "clustered"):
        sets = build_sets(Sc, yc, St, method, K, seed); hit = sets[np.arange(len(yt)), yt]
        cc = [hit[yt == c].mean() for c in range(K) if (yt == c).sum() >= 5]; ir = np.isin(yt, rare)
        out[method] = dict(coverage=hit.mean(), size=sets.sum(1).mean(), empty=(sets.sum(1) == 0).mean(),
                           cov_rare=hit[ir].mean() if ir.sum() >= 5 else np.nan, n_test_rare=int(ir.sum()),
                           class_cov_min=min(cc) if cc else np.nan)
    return out

def selftest():
    r = np.random.RandomState(0); K = 5; p = [.7, .2, .05, .03, .02]; nc, nt = 300, 5000; acc = {}
    def scores(y, n):
        S = r.rand(n, K); S[np.arange(n), y] *= 0.5; return S                    # true label gets smaller scores
    for rep in range(150):                                                       # one calibration draw is noisy: average over draws
        yc = r.choice(K, nc, p=p); yt = r.choice(K, nt, p=p)
        for m, v in evaluate(scores(yc, nc), yc, scores(yt, nt), yt, K, rep).items():
            for k, x in v.items(): acc.setdefault(m, {}).setdefault(k, []).append(x)
    res = {m: {k: float(np.nanmean(x)) for k, x in v.items()} for m, v in acc.items()}
    print(pd.DataFrame(res).T.round(3)); print("expected calibration counts:", [int(nc * q) for q in p], "(rare = fewer than", RARE, ")")
    assert abs(res["marginal"]["coverage"] - 0.9) < 0.02 and res["classwise"]["cov_rare"] > 0.88 and res["pooled"]["cov_rare"] > 0.85
    print("selftest OK")

def run(key, seed):
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from sens_test import votes
    from ucs_conformal_v2 import share
    from skExSTraCS import ExSTraCS
    from rs_test_all import aps_from_P
    import real_rules_test as RR
    from onehot_test import onehot
    nm, ver, n, p, ntr, nca, iters = RR.DS[key]; X0, y = RR.load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    if DEMO: iters = 1000
    idx = np.arange(len(y)); Itr, Ir, ytr, yr = train_test_split(idx, y, train_size=ntr, stratify=y, random_state=seed)
    Ic, It, yc, yt = train_test_split(Ir, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); It, yt = It[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); X = onehot(X0); Xtr, Xc, Xt = X[Itr], X[Ic], X[It]
    calcnt = np.bincount(yc, minlength=K); rows = []; random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=1000, nu=10, random_state=seed).fit(Xtr, ytr)
    Pc, Pt = share(votes(m, Xc)), share(votes(m, Xt)); cands = [("UCS_oh", Pc, Pt)]
    rf = GridSearchCV(RandomForestClassifier(300, random_state=seed), {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}, cv=3, n_jobs=1).fit(Xtr, ytr)
    cands.append(("RF_tuned_oh", rf.predict_proba(Xc), rf.predict_proba(Xt)))
    for name, pc, pt in cands:
        res = evaluate(aps_from_P(pc, Uc), yc, aps_from_P(pt, Ut), yt, K, seed)
        for tag, r in res.items():
            rows.append(dict(dataset=key, seed=seed, model=name, threshold=tag, n_classes=K, min_cal_per_class=int(calcnt.min()),
                             n_rare_classes=int((calcnt < RARE).sum()), **r))
    return rows

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    import real_rules_test as RR
    n = int(sys.argv[1]); wanted = [a for a in sys.argv[2:] if not a.startswith("--")] or list(RR.DS); done = set()
    if DEMO: OUT = "rare_class_results_demo.csv"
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
        o = pd.read_csv(OUT); print(o.groupby(["dataset", "model", "threshold"])[["coverage", "size", "cov_rare", "class_cov_min", "n_rare_classes"]].mean().round(3).to_string())
