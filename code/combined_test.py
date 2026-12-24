"""Combined procedure for rule-vote models: evidence smoothing + rank-based score + deferral by conflict.
Usage: python combined_test.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes combined_results.csv)
The three signals of a rule vote are used together:
  evidence : ES smoothing, shrink the vote shares toward uniform when the total vote is small  (UCS only: needs the total-vote scale T)
  order    : SAPS rank-based score (largest share + class rank), lambda in {0.5, 1, 2}
  conflict : defer the f=40% test cases whose largest share is lowest (1 - largest share); thresholds are calibrated ONLY on the
             calibration cases that pass the same rule, so the kept cases keep the coverage guarantee
Rows (class-wise thresholds, as in the paper):
  aps, saps_l, es_aps, es_saps_l                     (no deferral)
  +defer : the same four scores after deferral by conflict;   +rand : the same four after RANDOM deferral (control)
Reported on the KEPT cases: accuracy, coverage, set size, share and accuracy of single-label sets, coverage on model-free hard cases (10-NN).
Models: UCS, XCS, RF, GB (smoothing rows for UCS only).  --demo: breast cancer only, 100 calibration cases."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share, qhat
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P
from defer_saps_test import saps_scores, class_sets
OUT = "combined_results.csv"; ALPHA = R.ALPHA; MODELS = ["UCS", "XCS", "RF", "GB"]; F = 0.4; LAMS = (0.5, 1.0, 2.0); C_ES = 0.1

def smooth(V, T, c):
    K = V.shape[1]; return (V + c * T / K) / (V.sum(1, keepdims=True) + c * T)

def metrics(sets, y, P, hard):
    n = len(y)
    if n == 0: return dict(n_kept=0)
    hit = sets[np.arange(n), y]; sz = sets.sum(1); single = sz == 1
    return dict(n_kept=n, accuracy_kept=(P.argmax(1) == y).mean(), coverage=hit.mean(), size=sz.mean(), share_single=single.mean(),
                acc_single=(sets.argmax(1)[single] == y[single]).mean() if single.any() else np.nan,
                cov_hard_knn=hit[hard].mean() if hard.any() else np.nan)

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rr = np.random.RandomState(20_000 + seed); rc, rt = rr.rand(len(yc)), rr.rand(len(yt))
    rng2 = np.random.RandomState(10_000 + seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    rows = []
    for name in models:
        Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt)
        sc = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))}
        for lam in LAMS: sc[f"saps_{lam}"] = (saps_scores(Pc, Uc, lam), saps_scores(Pt, Ut, lam))
        if name == "UCS":
            Qc, Qt = smooth(Vc, T, C_ES), smooth(Vt, T, C_ES)
            sc["es_aps"] = (aps_from_P(Qc, Uc), aps_from_P(Qt, Ut))
            for lam in LAMS: sc[f"es_saps_{lam}"] = (saps_scores(Qc, Uc, lam), saps_scores(Qt, Ut, lam))
        confc, conft = 1 - Pc.max(1), 1 - Pt.max(1); tau = np.quantile(confc, 1 - F)
        regimes = {"none": (np.ones(len(yc), bool), np.ones(len(yt), bool)), "defer": (confc <= tau, conft <= tau), "rand": (rc >= F, rt >= F)}
        for rname, (mc, mt) in regimes.items():
            if rname != "none" and (mc.sum() < 10 or mt.sum() < 5): continue
            for sname, (Sc, St) in sc.items():
                rows.append(dict(dataset=dname, seed=seed, model=name, score=sname, regime=rname, n_classes=K, frac_kept=mt.mean(),
                                 **metrics(class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt], hard[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "combined_demo.csv"
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(); ds = {"breast_cancer": (d.data, d.target, 150, 100)}; models = ["UCS", "RF"]
    else:
        models = MODELS
        allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
        if extra:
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
