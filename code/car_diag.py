"""Why does UCS fail on car?  Looks at: cases with NO matching rule, total vote, accuracy per class, set size per class, number of rules.
Usage: python car_diag.py SEEDS [--demo]          (resumable; writes car_diag_results.csv)
Arms (the last two repeat rare-class training cases: a quick test of the class-imbalance explanation): iterations 10000/40000 x population N 1000/3000 (ordinal coding) and one arm with one-hot coding.  UCS nu=10, APS and ES-APS."""
import sys, os, time, random, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sens_test import votes
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from real_rules_test import load, DS
OUT = "car_diag_results.csv"; DEMO = "--demo" in sys.argv
ARMS = [("base", 10000, 1000, "ord"), ("iters40k", 40000, 1000, "ord"), ("N3000", 10000, 3000, "ord"), ("both", 40000, 3000, "ord"), ("onehot", 10000, 1000, "onehot"), ("over_onehot", 10000, 1000, "onehot+over"), ("over_ord", 10000, 1000, "ord+over")]

def onehot(X):
    return np.hstack([(X == v).astype(float)[:, :, None].reshape(len(X), -1) if False else (X[:, [j]] == np.unique(X[:, j])[None, :]).astype(float) for j in range(X.shape[1])])

def run(arm, iters, N, enc, seed):
    nm, ver, n, p, ntr, nca, _ = DS["car"]; X, y = load("car"); rng = np.random.RandomState(seed)
    if enc.startswith("onehot"): X = onehot(X)
    if DEMO: iters = 500
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if enc.endswith("+over"):   # test of the imbalance idea: repeat rare-class TRAINING cases until all classes have the same count (calibration and test untouched)
        ro = np.random.RandomState(500 + seed); cnt = np.bincount(ytr); sel = np.concatenate([ro.choice(np.where(ytr == c)[0], cnt.max(), replace=True) for c in range(len(cnt))])
        Xtr, ytr = Xtr[sel], ytr[sel]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=N, nu=10, random_state=seed).fit(Xtr, ytr)
    Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
    rows = []; ones = np.ones(len(yc), bool); onest = np.ones(len(yt), bool)
    for sc, (Sc, St) in {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), "es_aps": (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))}.items():
        sets = class_sets(Sc, yc, St, ones, onest); sz = sets.sum(1); pred = Pt.argmax(1)
        r = dict(arm=arm, seed=seed, score=sc, n_rules=len(m.population.popSet), no_rule_share=(Vt.sum(1) == 0).mean(), mean_total_vote=Vt.sum(1).mean(),
                 mean_max_share=Pt.max(1).mean(), accuracy=(pred == yt).mean(), coverage=sets[np.arange(len(yt)), yt].mean(), size=sz.mean(), single=(sz == 1).mean())
        for c in np.unique(y):
            k = yt == c; r[f"n_c{c}"] = k.sum(); r[f"recall_c{c}"] = (pred[k] == c).mean() if k.any() else np.nan; r[f"size_c{c}"] = sz[k].mean() if k.any() else np.nan
        rows.append(r)
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); done = set()
    if DEMO: OUT = "car_diag_demo.csv"
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.arm, o.seed))
    for arm, iters, N, enc in ARMS:
        for seed in range(n):
            if (arm, seed) in done: continue
            t = time.time(); pd.DataFrame(run(arm, iters, N, enc, seed)).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{arm} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    o = pd.read_csv(OUT); cols = ["n_rules", "no_rule_share", "mean_total_vote", "mean_max_share", "accuracy", "coverage", "size", "single"] + [c for c in o.columns if c.startswith(("recall_", "size_"))]
    print(o.groupby(["arm", "score"])[cols].mean().round(3).T.to_string())
