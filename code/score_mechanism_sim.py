"""Simulation: do LAC and margin under-cover the least confident cases when the probabilities are exactly right?
Usage: python score_mechanism_sim.py          (writes score_mechanism_synthetic.csv; about 20 seconds)
The shares are the TRUE class probabilities (Dirichlet draws, labels drawn from them).  Class-wise thresholds, alpha = 0.1, 4000 calibration and 4000 test cases.
Hard cases = the 20% test cases with the lowest top share."""
import numpy as np, pandas as pd
rng = np.random.RandomState(0); A = 0.1
def aps(P, U):
    o = np.argsort(-P, 1); Ps = np.take_along_axis(P, o, 1); c = np.cumsum(Ps, 1) - Ps; S = np.empty_like(P); np.put_along_axis(S, o, c + U[:, None] * Ps, 1); return S
def lac(P): return 1 - P
def mar(P):
    S = np.empty_like(P)
    for k in range(P.shape[1]): S[:, k] = np.delete(P, k, 1).max(1) - P[:, k]
    return S
def qh(s):
    n = len(s); return np.quantile(s, min(1, np.ceil((n + 1) * (1 - A)) / n))
def sets(Sc, yc, St):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; q = np.array([qh(s[yc == c]) for c in range(K)]); return St <= q[None, :]
res = []; dec = []
for conc in (0.3, 0.6, 1.0):
  for K in (3, 6):
    for rep in range(40):
        n = 4000; P = rng.dirichlet(np.ones(K) * conc, n + 4000); y = (P.cumsum(1) < rng.rand(len(P))[:, None]).sum(1).clip(0, K - 1)   # shares are the TRUE class probabilities
        Pc, yc, Pt, yt = P[:n], y[:n], P[n:], y[n:]; Uc, Ut = rng.rand(n), rng.rand(len(yt))
        hm = np.zeros(len(yt), bool); hm[np.argsort(Pt.max(1))[:int(.2 * len(yt))]] = True
        for tag, fc, ft in (("aps", aps(Pc, Uc), aps(Pt, Ut)), ("lac", lac(Pc), lac(Pt)), ("margin", mar(Pc), mar(Pt))):
            st = sets(fc, yc, ft); hit = st[np.arange(len(yt)), yt]
            res.append(dict(conc=conc, K=K, kind=tag, coverage=hit.mean(), size=st.sum(1).mean(), cov_hard=hit[hm].mean(), empty=(st.sum(1) == 0).mean()))
            bins = np.digitize(Pt.max(1), np.quantile(Pt.max(1), np.linspace(0, 1, 6)[1:-1]))
            for b in range(5): dec.append(dict(kind=tag, bin=b + 1, cov=hit[bins == b].mean()))
r = pd.DataFrame(res); print(r.groupby(["kind"])[["coverage", "size", "cov_hard", "empty"]].mean().round(3))
print(pd.DataFrame(dec).groupby(["kind", "bin"])["cov"].mean().unstack().round(3))
r.to_csv("score_mechanism_synthetic.csv", index=False)
