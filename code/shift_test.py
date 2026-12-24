"""Data-shift test: what happens to conformal coverage when the test data are NOT exchangeable with the calibration data?
Usage: python shift_test.py SEEDS [--demo] [dataset ...]      Writes shift_results.csv (resumable).
 Calibration cases come from the normal distribution. The test cases are re-sampled with a tilt along the first principal component of the
 training features: a case with standardised coordinate z is kept with weight exp(gamma*z); gamma = 0 (no shift), 1 (moderate), 2 (strong).
 The shift only uses the features (covariate shift). Models: UCS, RF.  Score: APS, class-wise thresholds (the paper's method).
 Reported: coverage, hard-case coverage (20% least confident), mean set size, for each gamma.   --demo = wine/iris/breast cancer only."""
import sys, os, random, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine, load_iris, load_breast_cancer
from skExSTraCS import ExSTraCS
from ucs_conformal_v2 import get_datasets, votes, share, make_sets
from rs_test_all import aps_from_P
ALPHA = 0.1; OUT = "shift_results.csv"; GAMMAS = (0.0, 1.0, 2.0); NT = 400
def datasets(demo):
    if demo:
        return {n: (f().data, f().target, ntr, nca) for n, f, ntr, nca in [("wine", load_wine, 70, 40), ("iris", load_iris, 60, 40), ("breast_cancer", load_breast_cancer, 150, 50)]}
    return {k: v for k, v in get_datasets().items() if k != "breast_tissue"}
def hard_cov(P, hit, frac=0.2):
    k = int(np.ceil(frac * len(hit))); return hit[np.argsort(P.max(1), kind="stable")[:k]].mean()
def one(name, seed, X, y, ntr, nca, iters):
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; pca = PCA(1).fit((Xtr - mu) / sd)
    z = pca.transform((Xt - mu) / sd)[:, 0]; z = (z - z.mean()) / (z.std() + 1e-9)
    Uc = rng.rand(len(yc)); rows = []
    random.seed(seed); np.random.seed(seed)
    mods = {"UCS": ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr),
            "RF": RandomForestClassifier(200, random_state=seed).fit(Xtr, ytr)}
    for mn, m in mods.items():
        f = (lambda A: votes(m, A)) if mn == "UCS" else (lambda A: m.predict_proba(A))
        Pc = share(f(Xc))
        for g in GAMMAS:
            w = np.exp(g * z); w /= w.sum(); idx = rng.choice(len(yt), min(NT, len(yt)), replace=True, p=w)   # tilted resample of the test cases
            Pt = share(f(Xt[idx])); Ut = rng.rand(len(idx)); sets = make_sets(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), ALPHA)
            hit = sets[np.arange(len(idx)), yt[idx]]
            rows.append(dict(dataset=name, seed=seed, model=mn, gamma=g, accuracy=(Pt.argmax(1) == yt[idx]).mean(), coverage=hit.mean(), hard_coverage=hard_cov(Pt, hit), size=sets.sum(1).mean()))
    return rows
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; n = int(args[0]); only = args[1:]; demo = "--demo" in sys.argv
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(); rows = done.to_dict("records")
    for name, (X, y, ntr, nca) in datasets(demo).items():
        if only and name not in only: continue
        iters = 10000 if X.shape[1] >= 30 else (500 if demo else 2000)
        for s in range(n):
            if len(done) and ((done.dataset == name) & (done.seed == s)).any(): continue
            rows += one(name, s, X, y, ntr, nca, iters); pd.DataFrame(rows).to_csv(OUT, index=False)
        print(name, "done", flush=True)
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(df.groupby(["model", "gamma"])[["accuracy", "coverage", "hard_coverage", "size"]].mean().round(3).to_string())
