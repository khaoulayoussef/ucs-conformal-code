"""Same experiment as real_rules_test.py, but EVERY model gets one-hot coded attributes (fair to UCS: ordinal codes pretend that categories are ordered).
Same splits, same random numbers and same hard cases as real_rules_test.py, so results can be paired by (dataset, seed).
Usage: python onehot_test.py SEEDS [--tabpfn] [--demo] [--over] [dataset ...]       (resumable; writes real_rules_onehot.csv, or real_rules_onehot_over.csv with --over)
--over: UCS and XCS only, with rare-class training cases repeated until the classes are balanced (calibration/test untouched).
Models: UCS_oh (nu=10, APS and ES-APS), XCS_oh, RF_tuned_oh, optional TabPFN_oh."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sens_test import votes, hard_mask
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
import real_rules_test as RR
try: from skXCS import XCS
except Exception: XCS = None
OVER = "--over" in sys.argv; OUT = "real_rules_onehot_over.csv" if OVER else "real_rules_onehot.csv"; TABPFN = "--tabpfn" in sys.argv; DEMO = "--demo" in sys.argv; MAXTEST = 1000

def onehot(X):
    return np.hstack([(X[:, [j]] == np.unique(X[:, j])[None, :]).astype(float) for j in range(X.shape[1])])

def run(key, seed):
    nm, ver, n, p, ntr, nca, iters = RR.DS[key]; X0, y = RR.load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    if DEMO: iters = 1000
    # same split and same random draws as real_rules_test.py (done on the ordinal matrix, then the same rows are one-hot coded)
    idx = np.arange(len(y)); Itr, Ir, ytr, yr = train_test_split(idx, y, train_size=ntr, stratify=y, random_state=seed)
    Ic, It, yc, yt = train_test_split(Ir, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); It, yt = It[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(X0[Itr], ytr, X0[It], yt, 10, seed)
    X = onehot(X0); Xtr, Xc, Xt = X[Itr], X[Ic], X[It]; cands = {}; info = {}
    if OVER:   # repeat rare-class TRAINING cases until all classes have the same count (calibration and test untouched)
        ro = np.random.RandomState(500 + seed); cnt = np.bincount(ytr); sel = np.concatenate([ro.choice(np.where(ytr == c)[0], cnt.max(), replace=True) for c in range(len(cnt))])
        Xtr, ytr = Xtr[sel], ytr[sel]
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=1000, nu=10, random_state=seed).fit(Xtr, ytr)
    Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
    cands["UCS_oh%s_aps" % ("_over" if OVER else "")] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt); cands["UCS_oh%s_es_aps" % ("_over" if OVER else "")] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1), Pt)
    info["UCS_oh_over" if OVER else "UCS_oh"] = len(m.population.popSet)
    if XCS is not None:
        random.seed(seed); np.random.seed(seed)
        m = XCS(learning_iterations=iters, N=1000, p_general=0.9 if p >= 30 else 0.5, random_state=seed).fit(Xtr, ytr)
        Vc, Vt = np.nan_to_num(m.predict_proba(Xc)), np.nan_to_num(m.predict_proba(Xt)); Pc, Pt = share(Vc), share(Vt)
        cands["XCS_oh%s_aps" % ("_over" if OVER else "")] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt)
    if OVER: mods = []; grid = None
    else: grid = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}
    if not OVER:
        mods = [("RF_tuned_oh", GridSearchCV(RandomForestClassifier(300, random_state=seed), grid, cv=3, n_jobs=1))]
        if TABPFN: mods.append(("TabPFN_oh", RR.tabpfn_model(seed)))
    for name, mod in mods:
        mod.fit(Xtr, ytr); pc, pt = mod.predict_proba(Xc), mod.predict_proba(Xt); cands[name + "_aps"] = (aps_from_P(pc, Uc), aps_from_P(pt, Ut), pt)
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for nm_, (Sc, St, P) in cands.items():
        sets = class_sets(Sc, yc, St, mc, mt); r = metrics(sets, yt, P, hard); hm = np.zeros(len(yt), bool)
        hm[np.argsort(P.max(1), kind="stable")[: int(np.ceil(0.2 * len(yt)))]] = True
        r.update(cov_hard_model=sets[np.arange(len(yt)), yt][hm].mean(), model=nm_, dataset=key, seed=seed, n_classes=K,
                 n_rules=info.get(nm_.split("_aps")[0].split("_es")[0], np.nan))
        rows.append(r)
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); wanted = [a for a in sys.argv[2:] if not a.startswith("--")]; done = set()
    if DEMO: OUT = "real_rules_onehot_over_demo.csv" if OVER else "real_rules_onehot_demo.csv"
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for key in (wanted or list(RR.DS)):
        for seed in range(n):
            if (key, seed) in done: continue
            t = time.time()
            try: rows = run(key, seed)
            except Exception as e: print(f"!! {key} seed {seed}: {str(e)[:200]}", flush=True); break
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{key} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["dataset", "model"])[["accuracy_kept", "coverage", "size", "share_single", "cov_hard_model"]].mean().round(3).to_string())
