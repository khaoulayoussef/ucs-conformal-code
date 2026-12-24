import sys, numpy as np, pandas as pd
from ucs_conformal_v2 import *
def aps_from_P(P, U, pen=None):
    S = np.zeros_like(P)
    for i in range(len(P)):
        cum = 0.0
        for r, c in enumerate(np.argsort(-P[i])):
            S[i, c] = cum + U[i] * P[i, c] + (0 if pen is None else pen[i, c, r]); cum += P[i, c]
    return S
def raps(P, U, lam, kreg):
    K = P.shape[1]; pen = np.zeros(P.shape + (K,))
    for r in range(K): pen[:, :, r] = lam * max(0, r + 1 - kreg)
    return aps_from_P(P, U, pen)
def rs_aps(V, U, T, lam):           # penalty grows when absolute rule support is small (rule-support regularized APS)
    P = share(V); supp = np.minimum(1.0, V / T); pen = np.repeat(lam * (1 - supp)[:, :, None], P.shape[1], axis=2)
    return aps_from_P(P, U, pen)
def es_aps(V, U, T, c):             # evidence-smoothed APS: shrink shares toward uniform when total vote is small
    K = V.shape[1]; P = (V + c * T / K) / (V.sum(1, keepdims=True) + c * T)
    return aps_from_P(P, U)
def run3(name, seed, X, y, ntr, nca, alpha=0.1, iters=2000):
    rng = np.random.RandomState(seed); K = len(np.unique(y))
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vtr, Vc, Vt = votes(m, Xtr), votes(m, Xc), votes(m, Xt); T = np.median(Vtr.sum(1))
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); conflict = share(Vt).max(1) < CONFLICT
    cfg = {"aps": lambda V, U: aps_from_P(share(V), U)}
    for lam in (0.02, 0.05): cfg[f"raps_l{lam}"] = (lambda l: lambda V, U: raps(share(V), U, l, 1))(lam)
    for lam in (0.1, 0.3): cfg[f"rs_aps_l{lam}"] = (lambda l: lambda V, U: rs_aps(V, U, T, l))(lam)
    for c in (0.1, 0.3, 1.0): cfg[f"es_aps_c{c}"] = (lambda c_: lambda V, U: es_aps(V, U, T, c_))(c)
    return [dict(dataset=name, seed=seed, method=k, **metrics(make_sets(f(Vc, Uc), yc, f(Vt, Ut), alpha), yt, K, conflict)) for k, f in cfg.items()]
if __name__ == "__main__":
    n = int(sys.argv[1]); rows = []
    for name, (X, y, ntr, nca) in [(k, v) for k, v in get_datasets().items() if k != "breast_tissue"]:
        for s in range(n): rows += run3(name, s, X, y, ntr, nca)
    df = pd.DataFrame(rows); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(df.groupby(["dataset", "method"], sort=False)[["coverage", "worst_class_cov", "cov_conflict", "size"]].mean().round(3))
