"""Real datasets whose labels come from logical rules (the regime where rule systems should help).
Usage: python real_rules_test.py SEEDS [--tabpfn] [--demo] [dataset ...]        (resumable; writes real_rules_results.csv)
Datasets (OpenML): monks1, monks2, monks3, tictactoe, krkp, car.  Needs internet the first time (files are cached in data_cache/).
Models: UCS_nu1, UCS_nu10, XCS, RF (default), RF_tuned (3-fold CV on the training part only), GB, optional TabPFN v2.
Scores: APS for all models; ES-APS (c=0.1) for the two UCS arms.  Class-wise thresholds, alpha=0.1, same random numbers for all models.
Metrics: accuracy, coverage, size, share of single-label sets, coverage on 10-NN hard cases and on the model's own 20% least confident cases."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sens_test import votes, hard_mask
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
try: from skXCS import XCS
except Exception: XCS = None
OUT = "real_rules_results.csv"; TABPFN = "--tabpfn" in sys.argv; DEMO = "--demo" in sys.argv; MAXTEST = 1000
# key: (OpenML name, version, cases, attributes, train size, calibration size, UCS/XCS iterations)
DS = {"monks1": ("monks-problems-1", 1, 556, 6, 280, 140, 10000), "monks2": ("monks-problems-2", 1, 601, 6, 300, 150, 10000),
      "monks3": ("monks-problems-3", 1, 554, 6, 280, 140, 10000), "tictactoe": ("tic-tac-toe", 1, 958, 9, 450, 250, 10000),
      "krkp": ("kr-vs-kp", 1, 3196, 36, 800, 500, 20000), "car": ("car", 1, 1728, 6, 800, 400, 10000)}

def load(key):
    nm, ver, n, p, ntr, nca, it = DS[key]; os.makedirs("data_cache", exist_ok=True); f = f"data_cache/real_{key}.csv"
    if not os.path.exists(f):
        from more_datasets2 import _fetch
        D = _fetch(nm, ver); X = D.data.copy() if isinstance(D.data, pd.DataFrame) else pd.DataFrame(np.asarray(D.data))
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]): X[c] = pd.factorize(X[c].astype(object))[0]
        X["__y__"] = [str(v) for v in np.asarray(D.target)]; X.to_csv(f, index=False)
    df = pd.read_csv(f); y = pd.factorize(df.pop("__y__").values)[0]
    X = df.apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()); X = X.loc[:, X.nunique() > 1].to_numpy(float)
    if abs(len(X) - n) > 0.02 * n or abs(X.shape[1] - p) > 2: print(f"!! {key}: shape {X.shape}, expected about {(n, p)} - check the dataset", flush=True)
    return X, y

def tabpfn_model(seed):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    try:
        import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception: dev = "cpu"
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=dev, random_state=seed)

def run(key, seed):
    nm, ver, n, p, ntr, nca, iters = DS[key]; X, y = load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    if DEMO: iters = 1000
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(Xtr, ytr, Xt, yt, 10, seed)
    cands = {}; info = {}
    for tag, nu in (("UCS_nu1", 1), ("UCS_nu10", 10)):
        random.seed(seed); np.random.seed(seed)
        m = ExSTraCS(learning_iterations=iters, N=1000, nu=nu, random_state=seed).fit(Xtr, ytr)
        Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
        cands[tag + "_aps"] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt); cands[tag + "_es_aps"] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1), Pt)
        info[tag] = len(m.population.popSet)
    if XCS is not None:
        random.seed(seed); np.random.seed(seed)
        m = XCS(learning_iterations=iters, N=1000, p_general=0.9 if p >= 30 else 0.5, random_state=seed).fit(Xtr, ytr)
        Vc, Vt = np.nan_to_num(m.predict_proba(Xc)), np.nan_to_num(m.predict_proba(Xt)); Pc, Pt = share(Vc), share(Vt)
        cands["XCS_aps"] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt)
    mods = [("RF", RandomForestClassifier(300, random_state=seed)), ("GB", GradientBoostingClassifier(random_state=seed))]
    grid = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}
    mods.append(("RF_tuned", GridSearchCV(RandomForestClassifier(300, random_state=seed), grid, cv=3, n_jobs=1)))
    if TABPFN: mods.append(("TabPFN", tabpfn_model(seed)))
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
    if DEMO: OUT = "real_rules_demo.csv"
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for key in (wanted or list(DS)):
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
