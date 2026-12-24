"""Interpretability costs: how big is the explanation of one prediction, for UCS, a decision tree and a random forest?
Usage: python interp_test.py SEEDS [--extra] [--demo] [dataset ...]      (resumable; writes interp_results.csv)
UCS : n_rules (rules in the population), mean_conditions (attributes tested per rule), match_per_case (rules that vote on one test case),
      expl_conditions = sum of the tested attributes over the rules that vote on one test case (what a reader must check)
DT  : leaves, expl_conditions = length of the path of one test case (tests a reader must check), depth
RF  : nodes (all trees), expl_conditions = sum of path lengths over the 100 trees for one test case
All: accuracy on the test set. Same splits as the other tests. XCS is not measured (its rule fields differ and were not tested)."""
import sys, os, time, random, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from skExSTraCS import ExSTraCS
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
OUT = "interp_results.csv"

def ucs_stats(m, Xt):
    pop = m.population.popSet
    mean_cond = float(np.mean([len(cl.specifiedAttList) for cl in pop])) if len(pop) else np.nan
    match, cond = [], []
    for x in Xt:
        m.population.makeEvalMatchSet(m, x); ref = list(m.population.matchSet)
        match.append(len(ref)); cond.append(sum(len(pop[r].specifiedAttList) for r in ref)); m.population.clearSets()
    return dict(n_rules=len(pop), mean_conditions=mean_cond, match_per_case=float(np.mean(match)), expl_conditions=float(np.mean(cond)))

def run_repeat(dname, seed, X, y, ntr, nca):
    p = X.shape[1]; iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    rng = np.random.RandomState(seed)
    if len(yt) > R.MAXTEST: keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    rows = []
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    rows.append(dict(dataset=dname, seed=seed, model="UCS", accuracy=float((m.predict(Xt) == yt).mean()), **ucs_stats(m, Xt)))
    dt = DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr); path = dt.decision_path(Xt)
    rows.append(dict(dataset=dname, seed=seed, model="DT", accuracy=float((dt.predict(Xt) == yt).mean()), n_rules=int(dt.get_n_leaves()),
                     mean_conditions=float(dt.get_depth()), match_per_case=1.0, expl_conditions=float((np.asarray(path.sum(1)).ravel() - 1).mean())))
    rf = RandomForestClassifier(n_estimators=100, random_state=seed).fit(Xtr, ytr)
    nodes = sum(t.tree_.node_count for t in rf.estimators_); plen = np.zeros(len(Xt))
    for t in rf.estimators_: plen += np.asarray(t.decision_path(Xt).sum(1)).ravel() - 1
    rows.append(dict(dataset=dname, seed=seed, model="RF", accuracy=float((rf.predict(Xt) == yt).mean()), n_rules=nodes,
                     mean_conditions=np.nan, match_per_case=100.0, expl_conditions=float(plen.mean())))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]
    if demo:
        OUT = "interp_demo.csv"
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
        print(pd.read_csv(OUT).groupby("model")[["accuracy", "n_rules", "mean_conditions", "match_per_case", "expl_conditions"]].mean().round(2).to_string())
