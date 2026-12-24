"""Dempster-Shafer combination of the matching rules of UCS (each rule = a simple support function).
Usage: python ds_test.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes ds_results.csv)
Rule r of class c_r: mass w_r = correctCount_r / (matchCount_r + 2) on {c_r}, rest on 'unknown'.  u_c = prod over matching rules of class c of (1 - w_r).
Dempster combination:  m({c}) = (1-u_c) * prod_{c'!=c} u_c' ;  m(unknown) = prod u_c ;  conflict K = 1 - sum m({c}) - m(unknown)
BetP(c) = (m({c}) + m(unknown)/K_classes) / (1 - K).
Scores (class-wise thresholds, alpha = 0.1): aps (shares), es_aps (the paper's), ds_aps (APS on BetP), ds_saps (SAPS lambda 0.5 on BetP).
Deferral of the 40% cases, by: share (1 - largest share, the paper's rule), ds_conflict (K), ds_ignorance (m(unknown)/(1-K)), ds_bet (1 - largest BetP), rand (control).
Thresholds are calibrated only on the calibration cases that pass the same rule. Same splits and metrics as combined_test.py."""
import sys, os, time, random, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import saps_scores, class_sets
from combined_test import metrics
OUT = "ds_results.csv"; ALPHA = R.ALPHA; F = 0.4

def rule_masses(m, X):
    """Returns V (the paper's votes) and U (n x K: product of (1 - w_r) per class over the matching rules)."""
    classes = sorted(m.env.formatData.phenotypeList); K = len(classes)
    V = np.zeros((len(X), K)); U = np.ones((len(X), K))
    for i, x in enumerate(X):
        m.population.makeEvalMatchSet(m, x)
        for ref in m.population.matchSet:
            cl = m.population.popSet[ref]; c = classes.index(cl.phenotype)
            V[i, c] += cl.fitness * cl.numerosity * m.env.formatData.classPredictionWeights[cl.phenotype]
            w = cl.correctCount / (cl.matchCount + 2.0)
            U[i, c] *= (1.0 - min(max(w, 0.0), 0.999))
        m.population.clearSets()
    return V, U

def ds_combine(U):
    n, K = U.shape; M = np.zeros((n, K))
    for c in range(K): M[:, c] = (1 - U[:, c]) * np.prod(np.delete(U, c, axis=1), axis=1)
    Om = np.prod(U, axis=1); Kc = np.clip(1 - M.sum(1) - Om, 0, 1); z = 1 - Kc
    ok = z > 1e-12
    Bet = np.where(ok[:, None], (M + Om[:, None] / K) / np.where(ok, z, 1)[:, None], 1.0 / K)
    ign = np.where(ok, Om / np.where(ok, z, 1), 1.0)
    return Bet, Kc, ign

def run_repeat(dname, seed, X, y, ntr, nca):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc_, Ut_ = rng.rand(len(yc)), rng.rand(len(yt)); rr = np.random.RandomState(20_000 + seed); rc, rt = rr.rand(len(yc)), rr.rand(len(yt))
    rng2 = np.random.RandomState(10_000 + seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    random.seed(seed); np.random.seed(seed)             # same fit as in the other tests
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vc, Uc = rule_masses(m, Xc); Vt, Ut = rule_masses(m, Xt); T = np.median(rule_masses(m, Xtr)[0].sum(1))
    Pc, Pt = share(Vc), share(Vt); Bc, Kc_, Ic = ds_combine(Uc); Bt, Kt_, It = ds_combine(Ut)
    sc = {"aps": (aps_from_P(Pc, Uc_), aps_from_P(Pt, Ut_)), "es_aps": (es_aps(Vc, Uc_, T, 0.1), es_aps(Vt, Ut_, T, 0.1)),
          "ds_aps": (aps_from_P(Bc, Uc_), aps_from_P(Bt, Ut_)), "ds_saps": (saps_scores(Bc, Uc_, 0.5), saps_scores(Bt, Ut_, 0.5))}
    crit = {"share": (1 - Pc.max(1), 1 - Pt.max(1)), "ds_conflict": (Kc_, Kt_), "ds_ignorance": (Ic, It), "ds_bet": (1 - Bc.max(1), 1 - Bt.max(1))}
    regimes = {"none": (np.ones(len(yc), bool), np.ones(len(yt), bool)), "rand": (rc >= F, rt >= F)}
    for k, (cc, ct) in crit.items():
        tau = np.quantile(cc, 1 - F); regimes[k] = (cc <= tau, ct <= tau)
    rows = []
    for rname, (mc, mt) in regimes.items():
        if rname != "none" and (mc.sum() < 10 or mt.sum() < 5): continue
        for sname, (Sc, St) in sc.items():
            rows.append(dict(dataset=dname, seed=seed, model="UCS", score=sname, regime=rname, n_classes=K, frac_kept=mt.mean(),
                             mean_conflict=float(Kt_.mean()), mean_ignorance=float(It.mean()),
                             **metrics(class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt], hard[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "ds_demo.csv"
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
        print(o.groupby(["regime", "score"])[["accuracy_kept", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
