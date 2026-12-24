"""UCS + conformal prediction experiment (v2).
Usage:  python ucs_conformal_v2.py 30        (30 random splits per dataset)
Needs:  pip install scikit-ExSTraCS scikit-learn numpy pandas ucimlrepo
Output: results.csv (every run) + summary table printed at the end.
"""
import os, sys, warnings, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, load_iris
from sklearn.model_selection import train_test_split
from skExSTraCS import ExSTraCS
warnings.filterwarnings("ignore")

MAX_TEST = 400      # cap test size so big datasets stay fast
CONFLICT = 0.8      # a case is a "conflict case" if the top class has < 80% of the rule vote

# ---------------------------------------------------------------- datasets
def uci(id_, ntr, nca, col=None):
    """Download a UCI dataset once, cache it as CSV in ./data_cache, return (X, y, ntr, nca)."""
    os.makedirs("data_cache", exist_ok=True)
    f = f"data_cache/uci_{id_}.csv"
    if not os.path.exists(f):
        from ucimlrepo import fetch_ucirepo
        D = fetch_ucirepo(id=id_)
        X = D.data.features.apply(pd.to_numeric, errors="coerce")
        t = D.data.targets
        y = t[col] if (col is not None and col in t.columns) else t.iloc[:, 0]
        df = X.copy(); df["__y__"] = y.values; df.to_csv(f, index=False)
    df = pd.read_csv(f)
    y = pd.factorize(df.pop("__y__"))[0]
    X = df.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(float)
    return X, y, ntr, nca

def openml(id_, ntr, nca):
    """Same as uci() but downloads from OpenML (used when UCI's downloader refuses a dataset)."""
    os.makedirs("data_cache", exist_ok=True)
    f = f"data_cache/openml_{id_}.csv"
    if not os.path.exists(f):
        from sklearn.datasets import fetch_openml
        D = fetch_openml(data_id=id_, as_frame=True, parser="auto")
        X = D.data.apply(pd.to_numeric, errors="coerce")
        df = X.copy(); df["__y__"] = D.target.astype(str).values; df.to_csv(f, index=False)
    df = pd.read_csv(f)
    y = pd.factorize(df.pop("__y__"))[0]
    X = df.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(float)
    return X, y, ntr, nca

def get_datasets():
    d = {}
    for name, loader, ntr, nca in [("breast_cancer", load_breast_cancer, 150, 50),
                                   ("wine", load_wine, 70, 40),
                                   ("iris", load_iris, 60, 40)]:
        X, y = loader(return_X_y=True); d[name] = (X, y, ntr, nca)
    for name, fn, args in [("dermatology", uci, (33, 140, 70)), ("vertebral", uci, (212, 120, 70)),
                           ("breast_tissue", openml, (1465, 45, 25)), ("ctg_nsp", uci, (193, 300, 150, "NSP"))]:
        try:
            d[name] = fn(*args)
        except Exception as e:
            print(f"!! could not load {name} ({str(e)[:80]}) -> skipped", flush=True)
    return d

# ---------------------------------------------------------------- rule votes
def votes(m, X):
    """Raw rule votes per class: sum of fitness*numerosity*class weight over the matching rules."""
    classes = sorted(m.env.formatData.phenotypeList)
    V = np.zeros((len(X), len(classes)))
    for i, x in enumerate(X):
        m.population.makeEvalMatchSet(m, x)
        for ref in m.population.matchSet:
            cl = m.population.popSet[ref]
            V[i, classes.index(cl.phenotype)] += cl.fitness * cl.numerosity * m.env.formatData.classPredictionWeights[cl.phenotype]
        m.population.clearSets()
    return V

def share(V):
    t = V.sum(1, keepdims=True)
    return np.divide(V, t, out=np.zeros_like(V), where=t > 0)

# ---------------------------------------------------------------- scores S[i, c]
def scores(V, kind, T, U):
    if kind == "vote_share": return 1 - share(V)                    # standard: 1 - vote share
    if kind == "absolute":   return 1 - np.minimum(1.0, V / T)      # absolute rule support
    if kind == "aps":                                               # generic APS reference
        P = share(V); S = np.zeros_like(P)
        for i in range(len(P)):
            cum = 0.0
            for c in np.argsort(-P[i]):
                S[i, c] = cum + U[i] * P[i, c]; cum += P[i, c]
        return S

def qhat(s, a):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def make_sets(Sc, yc, St, alpha, never_empty=False):
    """Mondrian: one threshold per class. never_empty: add the best class if the set is empty."""
    K = Sc.shape[1]; s_all = Sc[np.arange(len(yc)), yc]
    q = np.array([qhat(s_all[yc == c], alpha) if (yc == c).sum() > 0 else qhat(s_all, alpha) for c in range(K)])
    sets = St <= q[None, :]
    if never_empty:
        e = sets.sum(1) == 0; sets[e, St[e].argmin(1)] = True
    return sets

def sets_agreement(Sc, yc, ac, St, at, alpha):
    """One threshold per (class, agreement group). Group too small -> threshold = infinity (answer 'don't know')."""
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]
    gc, gt = (ac >= CONFLICT).astype(int), (at >= CONFLICT).astype(int)
    sets = np.zeros_like(St, dtype=bool)
    for g in (0, 1):
        for c in range(K):
            idx = (yc == c) & (gc == g); n = idx.sum()
            q = qhat(s[idx], alpha) if n >= np.ceil(1 / alpha) - 1 else np.inf
            sets[gt == g, c] = St[gt == g, c] <= q
    return sets

def metrics(sets, yt, K, conflict):
    size = sets.sum(1); hit = sets[np.arange(len(yt)), yt]
    cc = [hit[yt == c].mean() for c in range(K) if (yt == c).sum() > 0]
    return dict(coverage=hit.mean(), worst_class_cov=min(cc),
                cov_conflict=hit[conflict].mean() if conflict.any() else np.nan,
                empty=(size == 0).mean(), size=size.mean())

# ---------------------------------------------------------------- one run
def run(name, seed, X, y, ntr, nca, alpha=0.1, iters=2000):
    rng = np.random.RandomState(seed); K = len(np.unique(y))
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAX_TEST:
        keep = rng.choice(len(yt), MAX_TEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vtr, Vc, Vt = votes(m, Xtr), votes(m, Xc), votes(m, Xt)
    T = np.median(Vtr.sum(1)); Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    ac, at = share(Vc).max(1), share(Vt).max(1); conflict = at < CONFLICT
    runs = []
    for kind, ne in [("vote_share", False), ("vote_share", True), ("absolute", False), ("absolute", True), ("aps", False)]:
        Sc, St = scores(Vc, kind, T, Uc), scores(Vt, kind, T, Ut)
        runs.append((kind + ("+top1" if ne else ""), make_sets(Sc, yc, St, alpha, ne)))
    Sc, St = scores(Vc, "vote_share", T, Uc), scores(Vt, "vote_share", T, Ut)
    runs.append(("agreement_split", sets_agreement(Sc, yc, ac, St, at, alpha)))
    return [dict(dataset=name, seed=seed, method=mn, share_conflict=conflict.mean(),
                 **metrics(s, yt, K, conflict)) for mn, s in runs]

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rows = []
    for name, (X, y, ntr, nca) in get_datasets().items():
        print(f"{name}: {X.shape[0]} cases, {X.shape[1]} features, {len(np.unique(y))} classes", flush=True)
        for s in range(n): rows += run(name, s, X, y, ntr, nca)
        print("   done", flush=True)
    df = pd.DataFrame(rows); df.to_csv("results.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(df.groupby(["dataset", "method"], sort=False)[["coverage", "worst_class_cov", "cov_conflict", "empty", "size", "share_conflict"]].mean().round(3))
