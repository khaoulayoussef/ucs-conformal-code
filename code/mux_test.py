"""Where rule systems should win: multiplexer problems (feature interactions), clean and with 10% label noise.
Usage: python mux_test.py SEEDS [--tabpfn] [--stub]        (resumable; writes mux_results.csv)
Problems: 6-bit (k=2), 11-bit (k=3), 20-bit (k=4) multiplexer, noise 0 and 0.1.  Train 1000, calibration 500, test 1000 (fresh draws).
Models: UCS (nu=10 as in Orriols-Puig & Bernado-Mansilla 2006, N=1000), RF, GB, LR, optional TabPFN v2.
Scores: APS (all), ES-APS (UCS).  Class-wise thresholds, alpha=0.1.  Metrics as in the paper; hard cases = 10-NN disagreement (Hamming)
and the model's own 20% least confident test cases (cov_hard_model).  With noise, the 10-NN hard cases mostly contain flipped labels: read cov_hard_model."""
import sys, os, time, random, numpy as np, pandas as pd
from sens_test import votes, hard_mask
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
OUT = "mux_results.csv"; STUB = "--stub" in sys.argv; TABPFN = "--tabpfn" in sys.argv
CONF = [(2, 0.0, 10000), (3, 0.0, 20000), (4, 0.0, 40000), (2, 0.1, 10000), (3, 0.1, 20000), (4, 0.1, 40000)]  # (k, noise, UCS iterations)

def mux(n, k, rng, noise):
    L = k + 2 ** k; X = rng.randint(0, 2, (n, L)); idx = X[:, :k] @ (2 ** np.arange(k - 1, -1, -1)); y = X[np.arange(n), k + idx]
    if noise > 0: y = np.where(rng.rand(n) < noise, 1 - y, y)
    return X.astype(float), y.astype(int)

def tabpfn_model(seed):
    if STUB: return LogisticRegression(max_iter=2000)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    try:
        import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception: dev = "cpu"
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=dev, random_state=seed)

def run(k, noise, iters, seed):
    rng = np.random.RandomState(seed)
    Xtr, ytr = mux(1000, k, rng, noise); Xc, yc = mux(500, k, rng, noise); Xt, yt = mux(1000, k, rng, noise)
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(Xtr, ytr, Xt, yt, 10, seed)
    random.seed(seed); np.random.seed(seed)
    m = ExSTraCS(learning_iterations=iters, N=1000, nu=10, random_state=seed).fit(Xtr, ytr)
    Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
    cands = {"UCS_aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt), "UCS_es_aps": (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1), Pt)}
    mods = [("RF", RandomForestClassifier(300, random_state=seed)), ("GB", GradientBoostingClassifier(random_state=seed)), ("LR", LogisticRegression(max_iter=2000))]
    if TABPFN: mods.append(("TabPFN", tabpfn_model(seed)))
    for name, mod in mods:
        mod.fit(Xtr, ytr); pc, pt = mod.predict_proba(Xc), mod.predict_proba(Xt); cands[name + "_aps"] = (aps_from_P(pc, Uc), aps_from_P(pt, Ut), pt)
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for nm, (Sc, St, P) in cands.items():
        sets = class_sets(Sc, yc, St, mc, mt); r = metrics(sets, yt, P, hard)
        conf = P.max(1); hm = np.zeros(len(yt), bool); hm[np.argsort(conf, kind="stable")[: int(np.ceil(0.2 * len(yt)))]] = True
        r.update(cov_hard_model=sets[np.arange(len(yt)), yt][hm].mean(), model=nm, bits=k + 2 ** k, noise=noise, seed=seed, n_rules=len(m.population.popSet) if nm.startswith("UCS") else np.nan)
        rows.append(r)
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]); done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.bits, o.noise, o.seed))
    for k, noise, iters in (CONF[:2] if "--demo" in sys.argv else CONF):
        for seed in range(n):
            if (k + 2 ** k, noise, seed) in done: continue
            t = time.time(); rows = run(k, noise, iters, seed)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{k + 2 ** k}-bit noise {noise} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    o = pd.read_csv(OUT)
    print(o.groupby(["bits", "noise", "model"])[["accuracy_kept", "coverage", "size", "share_single", "cov_hard_model", "n_rules"]].mean().round(3).to_string())
