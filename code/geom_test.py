"""Rule-geometry score for UCS (idea of Narteni et al. 2025, adapted): a rule counts more when the case lies in the MIDDLE of its box and less when it lies near an edge.
Usage: python geom_test.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes geom_results.csv)
For a matching rule r and a case x: margin_r(x) = min over its numeric conditions of 2*min(x-lo, hi-x)/(hi-lo)   (1 = centre, 0 = edge; rules with no numeric condition: 1)
Vote of rule r = fitness*numerosity*class weight (the paper's vote) times  w_r = a + (1-a)*margin_r(x).
   base : a = 1 (the paper's votes)        g50 : a = 0.5        g0 : a = 0 (full weight on the position)
Scores: aps and es_aps (c = 0.1, total-vote scale from the training cases), each on the votes of its version.
Regimes: none, and defer = the 40% cases with the lowest largest share of THE SAME votes (thresholds on the kept calibration cases).
Same splits and metrics as combined_test.py."""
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
OUT = "geom_results.csv"; ALPHA = R.ALPHA; F = 0.4; AS = {"base": 1.0, "g50": 0.5, "g0": 0.0}

def geom_votes(m, X):
    """Returns {version: V} with the votes of the three versions."""
    classes = sorted(m.env.formatData.phenotypeList); K = len(classes); info = m.env.formatData.attributeInfoType
    V = {k: np.zeros((len(X), K)) for k in AS}
    for i, x in enumerate(X):
        m.population.makeEvalMatchSet(m, x)
        for ref in m.population.matchSet:
            cl = m.population.popSet[ref]; c = classes.index(cl.phenotype); mg = 1.0
            for j in range(len(cl.condition)):
                a = cl.specifiedAttList[j]
                if info[a]:
                    lo, hi = cl.condition[j]
                    if hi > lo: mg = min(mg, 2 * min(x[a] - lo, hi - x[a]) / (hi - lo))
            mg = min(max(mg, 0.0), 1.0)
            base = cl.fitness * cl.numerosity * m.env.formatData.classPredictionWeights[cl.phenotype]
            for k, a in AS.items(): V[k][i, c] += base * (a + (1 - a) * mg)
        m.population.clearSets()
    return V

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
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Gc, Gt, Gtr = geom_votes(m, Xc), geom_votes(m, Xt), geom_votes(m, Xtr)
    rows = []
    for ver in AS:
        Vc, Vt = Gc[ver], Gt[ver]; T = np.median(Gtr[ver].sum(1)); Pc, Pt = share(Vc), share(Vt)
        sc = {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), "es_aps": (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))}
        cc, ct = 1 - Pc.max(1), 1 - Pt.max(1); tau = np.quantile(cc, 1 - F)
        regimes = {"none": (np.ones(len(yc), bool), np.ones(len(yt), bool)), "defer": (cc <= tau, ct <= tau)}
        for rname, (mc, mt) in regimes.items():
            if rname != "none" and (mc.sum() < 10 or mt.sum() < 5): continue
            for sname, (Sc, St) in sc.items():
                rows.append(dict(dataset=dname, seed=seed, model="UCS", version=ver, score=sname, regime=rname, n_classes=K, frac_kept=mt.mean(),
                                 **metrics(class_sets(Sc, yc, St, mc, mt), yt[mt], Pt[mt], hard[mt])))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "geom_demo.csv"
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
        print(pd.read_csv(OUT).groupby(["regime", "score", "version"])[["accuracy_kept", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
