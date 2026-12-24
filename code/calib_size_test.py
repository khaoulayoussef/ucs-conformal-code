"""Calibration-size test: is UCS over-coverage (and the loose coverage) caused by small calibration sets?
Usage: python calib_size_test.py SEEDS [--demo] [dataset ...]       Writes calib_size_results.csv (resumable).
 The training set is fixed (same size as in the paper). The calibration size is varied over 25, 50, 100, 200, 400 (only sizes that leave at least
 100 test cases). Models: UCS and RF, APS with class-wise thresholds. The same test cases are used for all calibration sizes within a split.
 Reported: coverage, hard-case coverage (20% least confident), mean set size, and the spread of coverage between splits.
 --demo = wine / iris / breast cancer only, no internet."""
import sys, os, random, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine, load_iris, load_breast_cancer
from skExSTraCS import ExSTraCS
from ucs_conformal_v2 import get_datasets, votes, share, make_sets
from rs_test_all import aps_from_P
ALPHA = 0.1; OUT = "calib_size_results.csv"; SIZES = (25, 50, 100, 200, 400); MINTEST = 100; MAXTEST = 400
def datasets(demo):
    if demo:
        return {n: (f().data, f().target, ntr, 0) for n, f, ntr in [("wine", load_wine, 70), ("iris", load_iris, 60), ("breast_cancer", load_breast_cancer, 150)]}
    return {k: v for k, v in get_datasets().items() if k != "breast_tissue"}
def hard_cov(P, hit, frac=0.2):
    k = int(np.ceil(frac * len(hit))); return hit[np.argsort(P.max(1), kind="stable")[:k]].mean()
def one(name, seed, X, y, ntr, iters):
    rng = np.random.RandomState(seed); rows = []
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    sizes = [n for n in SIZES if len(yr) - n >= MINTEST]
    if not sizes: return rows
    random.seed(seed); np.random.seed(seed)
    mods = {"UCS": ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr), "RF": RandomForestClassifier(200, random_state=seed).fit(Xtr, ytr)}
    nmax = max(sizes)
    Xc_all, Xt, yc_all, yt = train_test_split(Xr, yr, train_size=nmax, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: k = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[k], yt[k]
    Ut = rng.rand(len(yt)); Uc_all = rng.rand(len(yc_all)); order = rng.permutation(len(yc_all))
    for mn, m in mods.items():
        f = (lambda A: votes(m, A)) if mn == "UCS" else (lambda A: m.predict_proba(A))
        Pt = share(f(Xt)); Pc_all = share(f(Xc_all))
        for n in sizes:
            idx = order[:n]; sets = make_sets(aps_from_P(Pc_all[idx], Uc_all[idx]), yc_all[idx], aps_from_P(Pt, Ut), ALPHA); hit = sets[np.arange(len(yt)), yt]
            rows.append(dict(dataset=name, seed=seed, model=mn, calib=n, coverage=hit.mean(), hard_coverage=hard_cov(Pt, hit), size=sets.sum(1).mean()))
    return rows
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; n = int(args[0]); only = args[1:]; demo = "--demo" in sys.argv
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(); rows = done.to_dict("records")
    for name, (X, y, ntr, _) in datasets(demo).items():
        if only and name not in only: continue
        iters = 10000 if X.shape[1] >= 30 else (500 if demo else 2000)
        for s in range(n):
            if len(done) and ((done.dataset == name) & (done.seed == s)).any(): continue
            rows += one(name, s, X, y, ntr, iters); pd.DataFrame(rows).to_csv(OUT, index=False)
        print(name, "done", flush=True)
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    g = df.groupby(["model", "calib"]).agg(coverage=("coverage", "mean"), cov_sd=("coverage", "std"), hard_coverage=("hard_coverage", "mean"), size=("size", "mean"), n=("coverage", "size")).round(3)
    print(g.to_string())
