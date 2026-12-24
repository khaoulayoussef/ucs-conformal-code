"""XCS tuning test: does tuning XCS change the conformal results? (the 'XCS was not tuned' limit of the paper)
Usage: python xcs_tune_test.py SEEDS [--demo] [dataset ...]       Writes xcs_tune_results.csv (resumable).
 For each dataset and split: XCS default (N=500, 2000 iterations)  vs  XCS tuned on a 30% validation part of the training set
 (grid: population N in {500,1500}, iterations in {2000,6000}); then the same APS conformal step as in the paper.
 Reported: accuracy, coverage, hard-case coverage (20% least confident), mean set size.   --demo = wine/iris/breast cancer only, no internet."""
import sys, os, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from skXCS import XCS
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine, load_iris, load_breast_cancer
from ucs_conformal_v2 import get_datasets, share, make_sets, qhat
from rs_test_all import aps_from_P
ALPHA = 0.1; OUT = "xcs_tune_results.csv"; GRID = list(itertools.product((500, 1500), (2000, 6000))); MAXTEST = 400
def datasets(demo):
    if demo:
        return {n: (f().data, f().target, ntr, nca) for n, f, ntr, nca in [("wine", load_wine, 70, 40), ("iris", load_iris, 60, 40), ("breast_cancer", load_breast_cancer, 150, 50)]}
    return {k: v for k, v in get_datasets().items() if k not in ("breast_tissue", "yeast")}   # XCS fails on yeast (as in the paper)
def probs(m, X): return np.nan_to_num(m.predict_proba(X))
def hard_cov(P, hit, frac=0.2):
    k = int(np.ceil(frac * len(hit))); idx = np.argsort(P.max(1), kind="stable")[:k]; return hit[idx].mean()
def one(name, seed, X, y, ntr, nca):
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: k = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[k], yt[k]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.3, stratify=ytr, random_state=seed)
    best = (-1, GRID[0])
    for N, it in GRID:
        a = (XCS(learning_iterations=it, N=N, random_state=seed).fit(Xa, ya).predict(Xv) == yv).mean()
        if a > best[0]: best = (a, (N, it))
    rows = []
    for tag, (N, it) in (("default", (500, 2000)), ("tuned", best[1])):
        m = XCS(learning_iterations=it, N=N, random_state=seed).fit(Xtr, ytr); Pc, Pt = share(probs(m, Xc)), share(probs(m, Xt))
        sets = make_sets(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), ALPHA); hit = sets[np.arange(len(yt)), yt]
        rows.append(dict(dataset=name, seed=seed, setting=tag, N=N, iters=it, accuracy=(Pt.argmax(1) == yt).mean(), coverage=hit.mean(),
                         hard_coverage=hard_cov(Pt, hit), size=sets.sum(1).mean()))
    return rows
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; n = int(args[0]); only = args[1:]; demo = "--demo" in sys.argv
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(); rows = done.to_dict("records")
    for name, (X, y, ntr, nca) in datasets(demo).items():
        if only and name not in only: continue
        for s in range(n):
            if len(done) and ((done.dataset == name) & (done.seed == s)).any(): continue
            rows += one(name, s, X, y, ntr, nca); pd.DataFrame(rows).to_csv(OUT, index=False)
        print(name, "done", flush=True)
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(df.groupby(["dataset", "setting"], sort=False)[["accuracy", "coverage", "hard_coverage", "size"]].mean().round(3).to_string())
    print("\nMeans over datasets:\n", df.groupby("setting")[["accuracy", "coverage", "hard_coverage", "size"]].mean().round(3).to_string())
