"""Test of two ideas from the literature on top of the UCS/XCS conformal sets.
Usage: python defer_saps_test.py SEEDS [--extra] [dataset ...]      (resumable; writes defer_results.csv)
 A  score variants (no deferral):   aps (class-wise, the paper's method) | saps_0.02 / saps_0.1 / saps_0.5 (SAPS: only the largest vote share + class rank)
                                    | temp_0.5 / temp_2 (APS after sharpening / softening the vote shares)
 B  deferral by conflict:           the f% test cases with the most conflicting votes (1 - largest vote share) are sent to the expert;
                                    the other cases get a conformal set calibrated ONLY on calibration cases that pass the same rule (valid for them).
                                    f in {0.2, 0.4, 0.6}.  Control: random deferral with the same f.
Reported on the cases that are kept (not deferred): accuracy, coverage, mean set size, share of singleton sets, accuracy of singletons."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share, qhat
from sklearn.model_selection import train_test_split
from rs_test_all import aps_from_P
OUT = "defer_results.csv"; ALPHA = R.ALPHA; MODELS = ["UCS", "XCS", "RF", "GB"]; FRACS = (0.2, 0.4, 0.6)

def saps_scores(P, U, lam):
    order = np.argsort(-P, axis=1); rank = np.empty_like(order); n, K = P.shape
    rank[np.arange(n)[:, None], order] = np.arange(K)[None, :]          # 0 = top class
    pmax = P.max(1, keepdims=True)
    return np.where(rank == 0, pmax * (1.0 + 0 * U[:, None]), pmax + (rank - 1 + U[:, None]) * lam)

def temp(P, T):
    Q = P ** (1.0 / T); return Q / np.maximum(Q.sum(1, keepdims=True), 1e-12)

def class_sets(Sc, yc, St, mc, mt):
    """class-wise thresholds computed on the calibration cases with mask mc; sets for the test cases with mask mt"""
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; allq = qhat(s[mc], ALPHA) if mc.sum() else np.inf
    q = np.array([qhat(s[mc & (yc == c)], ALPHA) if (mc & (yc == c)).sum() else allq for c in range(K)])
    return St[mt] <= q[None, :]

def metrics(sets, y, P):
    n = len(y)
    if n == 0: return dict(n_kept=0)
    hit = sets[np.arange(n), y]; sz = sets.sum(1); single = sz == 1; pred = P.argmax(1)
    return dict(n_kept=n, accuracy_kept=(pred == y).mean(), coverage=hit.mean(), size=sz.mean(), share_single=single.mean(),
                acc_single=(sets.argmax(1)[single] == y[single]).mean() if single.any() else np.nan)

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rr = np.random.RandomState(20_000 + seed); rc, rt = rr.rand(len(yc)), rr.rand(len(yt))
    rows = []
    for name in models:
        Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt); allc = np.ones(len(yc), bool); allt = np.ones(len(yt), bool)
        def add(kind, param, sets, mt, P):
            rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, param=param, n_classes=K, frac_kept=mt.mean(), **metrics(sets, yt[mt], P[mt])))
        # A. score variants, no deferral
        add("aps", 0.0, class_sets(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), allc, allt), allt, Pt)
        for lam in (0.02, 0.1, 0.5):
            add("saps", lam, class_sets(saps_scores(Pc, Uc, lam), yc, saps_scores(Pt, Ut, lam), allc, allt), allt, Pt)
        for Tm in (0.5, 2.0):
            Qc, Qt = temp(Pc, Tm), temp(Pt, Tm); add("temp", Tm, class_sets(aps_from_P(Qc, Uc), yc, aps_from_P(Qt, Ut), allc, allt), allt, Pt)
        # B. deferral by conflict, and random control (APS score, thresholds from the kept calibration cases only)
        confc, conft = 1 - Pc.max(1), 1 - Pt.max(1); Sc, St = aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)
        for f in FRACS:
            tau = np.quantile(confc, 1 - f); mc, mt = confc <= tau, conft <= tau
            if mc.sum() >= 10 and mt.sum() >= 5: add("defer_conflict", f, class_sets(Sc, yc, St, mc, mt), mt, Pt)
            mc, mt = rc >= f, rt >= f
            add("defer_random", f, class_sets(Sc, yc, St, mc, mt), mt, Pt)
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
