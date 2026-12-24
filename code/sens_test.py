"""Sensitivity of the paper's two fixed choices, on UCS (no deferral).
Usage: python sens_test.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes sens_results.csv)
(1) ES-APS smoothing constant c in {0.05, 0.1, 0.2, 0.4}  (the paper uses 0.1; APS is the reference).
(2) Model-free hard cases: share of the 10 -> k nearest training neighbours with another label, k in {5, 10, 20} (the paper uses 10); top 20% of cases.
Same fit, seeds and splits as combined_test.py / ds_test.py. Each row = (dataset, seed, k, score)."""
import sys, os, time, random, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
OUT = "sens_results.csv"; ALPHA = R.ALPHA
KS = (5, 10, 20); CS = (0.05, 0.1, 0.2, 0.4)

def votes(m, X):
    classes = sorted(m.env.formatData.phenotypeList); V = np.zeros((len(X), len(classes)))
    for i, x in enumerate(X):
        m.population.makeEvalMatchSet(m, x)
        for ref in m.population.matchSet:
            cl = m.population.popSet[ref]; c = classes.index(cl.phenotype)
            V[i, c] += cl.fitness * cl.numerosity * m.env.formatData.classPredictionWeights[cl.phenotype]
        m.population.clearSets()
    return V

def hard_mask(Ztr, ytr, Zt, yt, k, seed):
    idx = NearestNeighbors(n_neighbors=min(k, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1); rng2 = np.random.RandomState(10_000 + seed)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    return hard

def run_repeat(dname, seed, X, y, ntr, nca):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc_, Ut_ = rng.rand(len(yc)), rng.rand(len(yt))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    hards = {k: hard_mask(Ztr, ytr, Zt, yt, k, seed) for k in KS}
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
    sc = {"aps": (aps_from_P(Pc, Uc_), aps_from_P(Pt, Ut_))}
    for c in CS: sc[f"es_aps_c{c}"] = (es_aps(Vc, Uc_, T, c), es_aps(Vt, Ut_, T, c))
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for sname, (Sc, St) in sc.items():
        sets = class_sets(Sc, yc, St, mc, mt)
        for k, hard in hards.items():
            rows.append(dict(dataset=dname, seed=seed, model="UCS", score=sname, k=k, n_classes=K,
                             **metrics(sets, yt, Pt, hard)))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "sens_demo.csv"
        from sklearn.datasets import load_breast_cancer, load_wine
        d = load_breast_cancer(); w = load_wine()
        ds = {"breast_cancer": (d.data, d.target, 150, 100), "wine": (w.data, w.target, 70, 50)}
    else:
        allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
        if "--extra" in args:
            from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
        ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            if (dname, seed) in done: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["k", "score"])[["accuracy_kept", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
