"""TabPFN baseline on the same protocol as combined_test.py (same splits, class-wise thresholds, same metrics).
Usage: python tabpfn_test.py SEEDS [--extra] [--stub] [--demo] [--v35] [dataset ...]     (resumable; writes tabpfn_results.csv)
Install once:  pip install tabpfn      (scikit-learn 1.8 or 1.9 needed)
By default it uses TabPFN version 2 (open weights, NO license login needed).  --v35 uses the newest gated model (needs TABPFN_TOKEN).
Rows: models TabPFN and RF; scores aps and saps_1.0; regimes none and defer (40% most conflicting cases deferred, thresholds
calibrated on the kept calibration cases). --stub replaces TabPFN by logistic regression (only to test the script)."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P
from defer_saps_test import saps_scores, class_sets
from combined_test import metrics
OUT = "tabpfn_results.csv"; F = 0.4; STUB = "--stub" in sys.argv; V35 = "--v35" in sys.argv

def tabpfn_probs(seed, Xtr, ytr, Xs):
    if STUB:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    else:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        try:
            import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception: dev = "cpu"
        ver = ModelVersion.V3_5 if V35 else ModelVersion.V2
        m = TabPFNClassifier.create_default_for_version(ver, device=dev, random_state=seed).fit(Xtr, ytr)
    return [m.predict_proba(X) for X in Xs]

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rng2 = np.random.RandomState(10_000 + seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    rows = []
    for name in models:
        if name == "TabPFN": Pc, Pt = tabpfn_probs(seed, Xtr, ytr, [Xc, Xt])
        else:
            Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname); Pc, Pt = share(Vc), share(Vt)
        sc = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), "saps_1.0": (saps_scores(Pc, Uc, 1.0), saps_scores(Pt, Ut, 1.0))}
        confc, conft = 1 - Pc.max(1), 1 - Pt.max(1); tau = np.quantile(confc, 1 - F)
        for rname, (mc, mt) in {"none": (np.ones(len(yc), bool), np.ones(len(yt), bool)), "defer": (confc <= tau, conft <= tau)}.items():
            if rname != "none" and (mc.sum() < 10 or mt.sum() < 5): continue
            for sname, (Sc, St) in sc.items():
                rows.append(dict(dataset=dname, seed=seed, model=name, score=sname, regime=rname, n_classes=K, frac_kept=mt.mean(),
                                 **metrics(class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt], hard[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]; models = ["TabPFN", "RF"]
    if demo:
        OUT = "tabpfn_demo.csv"
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(); ds = {"breast_cancer": (d.data, d.target, 150, 100)}
    else:
        allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
        if "--extra" in args:
            from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
        ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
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
        print(o.groupby(["model", "regime", "score"])[["accuracy_kept", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
