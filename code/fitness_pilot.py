"""PILOT (piste A): do rules trained with a different fitness give better conformal sets?
Usage: python fitness_pilot.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes fitness_pilot_results.csv)
UCS fitness of a rule = accuracy ** nu.   The paper uses nu = 1 (a weak push towards accurate rules).  Arms (same data, same splits, library default compaction as in the paper):
   nu1     : the paper's setting
   nu5     : accuracy ** 5          (stronger push: rules that are often wrong lose votes)
   nu10    : accuracy ** 10
   wilson5 : (lower confidence bound of the accuracy, z = 1) ** 5   (a rule seen few times is not trusted: fewer noisy rules that split the vote)
Each arm is fitted and evaluated like the other tests: ES-APS and APS, regimes none and defer (40% of cases, by vote conflict), class-wise thresholds, alpha = 0.1.
Reports accuracy, number of rules, coverage, size, share of single-label sets, and coverage on model-free hard cases.  A pilot, not a method yet."""
import sys, os, time, random, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import votes, share
from skExSTraCS import ExSTraCS
from skExSTraCS.Classifier import Classifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
OUT = "fitness_pilot_results.csv"; ALPHA = R.ALPHA; F = 0.4
ARMS = {"nu1": ("acc", 1), "nu5": ("acc", 5), "nu10": ("acc", 10), "wilson5": ("wilson", 5)}
_orig = Classifier.updateFitness

def _wilson_fitness(self, model):
    n = max(self.matchCount, 1); p = self.correctCount / float(n); z = 1.0
    lb = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    self.fitness = pow(max(lb, 0.0), model.nu)

def run_repeat(dname, seed, X, y, ntr, nca):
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
    for arm, (kind, nu) in ARMS.items():
        Classifier.updateFitness = _wilson_fitness if kind == "wilson" else _orig
        try:
            random.seed(seed); np.random.seed(seed)
            m = ExSTraCS(learning_iterations=iters, N=500, nu=nu, random_state=seed).fit(Xtr, ytr)
        finally:
            Classifier.updateFitness = _orig
        Vc, Vt, Vtr = votes(m, Xc), votes(m, Xt), votes(m, Xtr); T = np.median(Vtr.sum(1)); Pc, Pt = share(Vc), share(Vt)
        sc = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), "es_aps": (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))}
        cc, ct = 1 - Pc.max(1), 1 - Pt.max(1); tau = np.quantile(cc, 1 - F)
        regimes = {"none": (np.ones(len(yc), bool), np.ones(len(yt), bool)), "defer": (cc <= tau, ct <= tau)}
        for rname, (mc, mt) in regimes.items():
            if rname != "none" and (mc.sum() < 10 or mt.sum() < 5): continue
            for sname, (Sc, St) in sc.items():
                rows.append(dict(dataset=dname, seed=seed, arm=arm, score=sname, regime=rname, n_classes=K, n_rules=len(m.population.popSet), frac_kept=mt.mean(),
                                 **metrics(class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt], hard[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "fitness_pilot_demo.csv"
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
        print(pd.read_csv(OUT).groupby(["regime", "score", "arm"])[["accuracy_kept", "n_rules", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
