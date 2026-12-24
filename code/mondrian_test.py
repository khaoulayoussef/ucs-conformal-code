"""Mondrian-by-conflict conformal prediction (conditional coverage by rule conflict).
Usage: python mondrian_test.py SEEDS [--extra] [dataset ...]      (resumable; writes mondrian_results.csv)
Groups (cut points = terciles of the CALIBRATION set, so the test set is never used):
  conf    : model confidence = largest vote share      (low / mid / high)   -> UCS, XCS, RF, LR, GB, DT
  support : total rule vote relative to the median     (few / some / many matching rules) -> UCS only
Methods (all with the APS score; ES-APS also for UCS):
  aps      : one threshold per class (the paper's method)
  mond_g   : one threshold per group (pooled over classes)
  mond_cg  : one threshold per (class, group); a cell with < NMIN calibration cases falls back to the class threshold
Evaluation: coverage inside each test group (g_min = smallest), size, coverage on model-free hard cases, wsc, ssc."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share, qhat
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
ALPHA = R.ALPHA
from rs_test_all import aps_from_P, es_aps
OUT = "mondrian_results.csv"; NMIN = 10; MODELS = ["UCS", "XCS", "RF", "LR", "GB", "DT"]

def groups(v_c, v_t, k=3):
    cuts = np.quantile(v_c, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(cuts, v_c, side="right"), np.searchsorted(cuts, v_t, side="right")

def mond_sets(Sc, yc, gc, St, gt, alpha, mode):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; G = gc.max() + 1
    qc = np.array([qhat(s[yc == c], alpha) if (yc == c).sum() else qhat(s, alpha) for c in range(K)])
    if mode == "class": return St <= qc[None, :]
    if mode == "g":
        qg = np.array([qhat(s[gc == g], alpha) if (gc == g).sum() >= NMIN else np.inf for g in range(G)])
        return St <= qg[gt][:, None]
    q = np.full((K, G), np.nan)
    for c in range(K):
        for g in range(G):
            m = (yc == c) & (gc == g); q[c, g] = qhat(s[m], alpha) if m.sum() >= NMIN else qc[c]
    return St <= q[:, gt].T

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
        gvars = {"conf": (Pc.max(1), Pt.max(1))}
        if name == "UCS": gvars["support"] = (Vc.sum(1), Vt.sum(1))
        scores = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))}
        if name == "UCS": scores["es_aps"] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))
        for gname, (vc, vt) in gvars.items():
            gc, gt = groups(vc, vt)
            for sname, (Sc, St) in scores.items():
                for method, mode in (("aps_class", "class"), ("mond_g", "g"), ("mond_cg", "cg")):
                    sets = mond_sets(Sc, yc, gc, St, gt, ALPHA, mode); hit = sets[np.arange(len(yt)), yt]; sz = sets.sum(1)
                    gcov = [hit[gt == g].mean() if (gt == g).sum() >= 10 else np.nan for g in range(3)]
                    gsz = [sz[gt == g].mean() if (gt == g).sum() >= 10 else np.nan for g in range(3)]
                    rows.append(dict(dataset=dname, seed=seed, model=name, group=gname, score=sname, method=method, accuracy=acc, n_classes=K,
                        coverage=hit.mean(), size=sz.mean(), g0_cov=gcov[0], g1_cov=gcov[1], g2_cov=gcov[2], g_min=np.nanmin(gcov) if not np.all(np.isnan(gcov)) else np.nan,
                        g0_size=gsz[0], g1_size=gsz[1], g2_size=gsz[2], cov_hard_knn=hit[hard].mean(), size_hard_knn=sz[hard].mean(),
                        wsc=R.wsc(Zt, hit, dirs), ssc=R.ssc(sz, hit)))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
