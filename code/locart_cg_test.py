"""Class-and-leaf thresholds: a tree on the rule-vote signals, then one threshold per (class, leaf).
Usage: python locart_cg_test.py SEEDS [--demo] [--all] [--allmodels] [dataset ...]   (resumable; writes locart_cg_results.csv)
Question: does keeping the class-wise thresholds INSIDE each tree leaf keep the class and hard-case coverage of the paper's method
while giving shorter sets?  (pooling over classes, as in locart_test.py, lost class and hard-case coverage)
Methods (APS score; ES-APS also for UCS):
  aps_class    : one threshold per class (the paper's method)
  mond_cg      : one threshold per (class, confidence tercile)      [from mondrian_test.py]
  loc_cg       : tree on the vote signals (same calibration set), one threshold per (class, leaf)
  loc_cg_split : same, half of the calibration set builds the tree, the other half gives the thresholds
A (class, leaf) cell with fewer than NMIN calibration cases uses the class threshold.  Default models: UCS, XCS, RF, GB (--allmodels: all six).
Default datasets: those with at least 100 calibration cases (--all: every dataset).  --demo: breast cancer only, 250 calibration cases."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share, qhat
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor
from rs_test_all import aps_from_P, es_aps
from mondrian_test import groups, mond_sets
from locart_test import signals
ALPHA = R.ALPHA
OUT = "locart_cg_results.csv"; MINLEAF = 30; NMIN = 10
ALLM = ["UCS", "XCS", "RF", "LR", "GB", "DT"]; MODELS = ["UCS", "XCS", "RF", "GB"]

def loc_cg_sets(Fc, Sc, yc, Ft, St, alpha, split, rng, minleaf=MINLEAF):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; n = len(yc)
    qc = np.array([qhat(s[yc == c], alpha) if (yc == c).sum() else qhat(s, alpha) for c in range(K)])
    if split:
        perm = rng.permutation(n); a, b = perm[: n // 2], perm[n // 2:]
    else:
        a = b = np.arange(n)
    nleaf = len(a) // minleaf
    if nleaf < 2:     # too few calibration cases for two leaves: class-wise thresholds
        return St <= qc[None, :], np.zeros(len(Ft), int), 1
    tree = DecisionTreeRegressor(min_samples_leaf=minleaf, max_leaf_nodes=nleaf, random_state=0).fit(Fc[a], s[a])
    lb, lt = tree.apply(Fc[b]), tree.apply(Ft)
    q = {}
    for l in np.unique(tree.apply(Fc[a])):
        row = np.empty(K)
        for c in range(K):
            m = (lb == l) & (yc[b] == c)
            row[c] = qhat(s[b][m], alpha) if m.sum() >= NMIN else qc[c]
        q[l] = row
    thr = np.array([q.get(l, qc) for l in lt])        # (n_test, K)
    return St <= thr, lt, len(q)

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    rng2 = np.random.RandomState(10_000 + seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    dirs = rng2.randn(200, Zt.shape[1]); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rows = []
    for name in models:
        Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt); acc = (Pt.argmax(1) == yt).mean()
        Fc, Ft = signals(Vc, Pc), signals(Vt, Pt)
        scores = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))}
        if name == "UCS": scores["es_aps"] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))
        for sname, (Sc, St) in scores.items():
            gc, gt = groups(Pc.max(1), Pt.max(1)); out = {}
            out["aps_class"] = (mond_sets(Sc, yc, gc, St, gt, ALPHA, "class"), None, 1)
            out["mond_cg"] = (mond_sets(Sc, yc, gc, St, gt, ALPHA, "cg"), gt, 3)
            for method, split in (("loc_cg", False), ("loc_cg_split", True)):
                out[method] = loc_cg_sets(Fc, Sc, yc, Ft, St, ALPHA, split, np.random.RandomState(seed))
            for method, (sets, grp, nl) in out.items():
                hit = sets[np.arange(len(yt)), yt]; sz = sets.sum(1)
                gcov = [hit[grp == g].mean() for g in np.unique(grp) if (grp == g).sum() >= 10] if grp is not None else []
                ccov = [hit[yt == c].mean() for c in range(K) if (yt == c).sum() >= 5]
                rows.append(dict(dataset=dname, seed=seed, model=name, score=sname, method=method, accuracy=acc, n_classes=K, n_groups=nl,
                    coverage=hit.mean(), size=sz.mean(), g_min=min(gcov) if gcov else np.nan, class_min=min(ccov),
                    cov_hard_knn=hit[hard].mean(), size_hard_knn=sz[hard].mean(), wsc=R.wsc(Zt, hit, dirs), ssc=R.ssc(sz, hit)))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args; use_all = "--all" in args
    models = ALLM if "--allmodels" in args else MODELS
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "locart_cg_demo.csv"
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(); ds = {"breast_cancer": (d.data, d.target, 150, 250)}; models = ["UCS", "RF"]
    else:
        allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
        ds = {k: v for k, v in allds.items() if (not wanted or k in wanted) and (use_all or wanted or v[3] >= 100)}
        print("datasets used:", {k: v[3] for k, v in ds.items()}, flush=True)
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in models if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["model", "score", "method"])[["coverage", "size", "cov_hard_knn", "wsc", "g_min", "class_min", "n_groups"]].mean().round(3).to_string())
