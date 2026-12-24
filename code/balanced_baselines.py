"""Answers reviewer remark M5: give the BASELINES the same class-balancing as UCS and XCS (rare-class training cases repeated until all classes have equal counts;
calibration and test data untouched, so coverage stays valid).  One-hot coding, same splits, same random draws and same hard cases as onehot_test.py,
so rows can be paired with real_rules_onehot.csv and real_rules_onehot_over.csv by (dataset, seed).
Usage: python balanced_baselines.py SEEDS [--tabpfn] [--demo] [dataset ...]      (resumable; writes real_rules_onehot_baselines_over.csv)
Default datasets: car monks2 (the two where balancing mattered).  Add others by name, e.g. python balanced_baselines.py 30 --tabpfn car monks2 tictactoe
Models: RF_tuned_oh_over (3-fold CV grid on the balanced training set) and, with --tabpfn, TabPFN_oh_over."""
import sys, os, time, warnings
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")   # car balanced has more than 1000 training cases
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sens_test import hard_mask
from rs_test_all import aps_from_P
from defer_saps_test import class_sets
from combined_test import metrics
import real_rules_test as RR
from onehot_test import onehot
OUT = "real_rules_onehot_baselines_over.csv"; TABPFN = "--tabpfn" in sys.argv; DEMO = "--demo" in sys.argv; MAXTEST = 1000

def run(key, seed):
    nm, ver, n, p, ntr, nca, iters = RR.DS[key]; X0, y = RR.load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    idx = np.arange(len(y)); Itr, Ir, ytr, yr = train_test_split(idx, y, train_size=ntr, stratify=y, random_state=seed)
    Ic, It, yc, yt = train_test_split(Ir, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); It, yt = It[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(X0[Itr], ytr, X0[It], yt, 10, seed)
    X = onehot(X0); Xtr, Xc, Xt = X[Itr], X[Ic], X[It]
    ro = np.random.RandomState(500 + seed); cnt = np.bincount(ytr)      # same repetition rule and random numbers as onehot_test.py --over
    sel = np.concatenate([ro.choice(np.where(ytr == c)[0], cnt.max(), replace=True) for c in range(len(cnt))]); Xtr, ytr = Xtr[sel], ytr[sel]
    grid = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}
    mods = [("RF_tuned_oh_over", GridSearchCV(RandomForestClassifier(300, random_state=seed), grid, cv=3, n_jobs=1))]
    if TABPFN: mods.append(("TabPFN_oh_over", RR.tabpfn_model(seed)))
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for name, mod in mods:
        mod.fit(Xtr, ytr); pc, pt = mod.predict_proba(Xc), mod.predict_proba(Xt)
        sets = class_sets(aps_from_P(pc, Uc), yc, aps_from_P(pt, Ut), mc, mt); r = metrics(sets, yt, pt, hard); hm = np.zeros(len(yt), bool)
        hm[np.argsort(pt.max(1), kind="stable")[: int(np.ceil(0.2 * len(yt)))]] = True
        r.update(cov_hard_model=sets[np.arange(len(yt)), yt][hm].mean(), model=name + "_aps", dataset=key, seed=seed, n_classes=K); rows.append(r)
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); wanted = [a for a in sys.argv[2:] if not a.startswith("--")] or ["car", "monks2"]; done = set()
    if DEMO: OUT = "real_rules_onehot_baselines_over_demo.csv"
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
        o = pd.read_csv(OUT); print(o.groupby(["dataset", "model"])[["accuracy_kept", "coverage", "size", "share_single", "cov_hard_model"]].mean().round(3).to_string())
