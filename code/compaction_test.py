"""Does rule compaction make UCS readable without hurting it?  (ExSTraCS built-in compaction methods)
Usage: python compaction_test.py SEEDS [--extra] [--demo] [--withfu2] [dataset ...]      (resumable; writes compaction_results.csv)
One UCS is trained WITHOUT compaction (rule_compaction=None); then each method is applied to a copy of it:
   none (all rules), QRF (the default of the library), PDRC, QRC, CRA2, Fu2     (Fu2 only with --withfu2: it is very slow and emptied the rule set in our test)
For each version: n_rules, mean_conditions (tests per rule), match_per_case (rules that vote on one case), expl_conditions (conditions a reader must check),
accuracy, and the conformal result with ES-APS and APS (class-wise thresholds, alpha = 0.1): coverage, set size, coverage on model-free hard cases (10-NN).
NOTE: the paper's runs use the library default (QRF); 'QRF' here should give about the same rules.  Same splits as the other tests."""
import sys, os, time, copy, random, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import votes, share, make_sets
from skExSTraCS import ExSTraCS
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from rs_test_all import aps_from_P, es_aps
from combined_test import metrics
OUT = "compaction_results.csv"; ALPHA = R.ALPHA

def readability(m, Xt):
    pop = m.population.popSet
    mc = float(np.mean([len(cl.specifiedAttList) for cl in pop])) if len(pop) else np.nan; match, cond = [], []
    for x in Xt:
        m.population.makeEvalMatchSet(m, x); ref = list(m.population.matchSet)
        match.append(len(ref)); cond.append(sum(len(pop[r].specifiedAttList) for r in ref)); m.population.clearSets()
    return dict(n_rules=len(pop), mean_conditions=mc, match_per_case=float(np.mean(match)), expl_conditions=float(np.mean(cond)))

def run_repeat(dname, seed, X, y, ntr, nca, methods):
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
    base = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed, rule_compaction=None).fit(Xtr, ytr)
    rows = []
    for meth in methods:
        t0 = time.time(); m = copy.deepcopy(base)
        try:
            if meth != "none": m.post_training_rule_compaction(method=meth)
        except Exception as e:
            print(f"   {dname} seed {seed} {meth} failed: {str(e)[:80]}", flush=True); continue
        if len(m.population.popSet) == 0: continue
        Vc, Vt, Vtr = votes(m, Xc), votes(m, Xt), votes(m, Xtr); T = np.median(Vtr.sum(1)); Pc, Pt = share(Vc), share(Vt)
        acc = float((Pt.argmax(1) == yt).mean())
        for sname, (Sc, St) in {"aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), "es_aps": (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))}.items():
            rows.append(dict(dataset=dname, seed=seed, method=meth, score=sname, n_classes=K, accuracy=acc, secs=time.time() - t0, **readability(m, Xt),
                             **metrics(make_sets(Sc, yc, St, ALPHA), yt, Pt, hard)))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    methods = ["none", "QRF", "PDRC", "QRC", "CRA2"] + (["Fu2"] if "--withfu2" in args else [])
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "compaction_demo.csv"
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
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, methods)
            if rows: pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); o = o[o.score == "es_aps"]
        print(o.groupby("method")[["accuracy", "n_rules", "mean_conditions", "match_per_case", "expl_conditions", "coverage", "size", "cov_hard_knn", "secs"]].mean().round(2).to_string())
