"""Other conformal scores next to APS, for the rule systems.
Usage: python score_test.py SEEDS [--extra] [--calib] [dataset ...]      (resumable; writes score_results.csv, or score_calib_results.csv with --calib)
       python score_test.py --selftest                          (no data needed, checks the scores and the thresholds)

Question: is the conclusion of the paper (rules give shorter valid sets in some regimes, and the least confident cases are under-covered) tied to APS?
Same splits, same models and same class-wise thresholds (alpha = 0.1, all calibration cases) as the rest of the paper.  Only the score changes:
   aps      randomised APS on the raw vote shares (the paper's reference)
   es_aps   ES-APS (c = 0.1), UCS only, as in the paper
   lac      1 - p(label)                       (least ambiguous sets; usually the shortest sets, may be empty)
   margin   max over the other labels of p, minus p(label)      (small when the label wins clearly)
Reported per run: coverage, size, share of single-label sets, share of empty sets,
   cov_hard_model (coverage on the 20% cases where the model's top share is lowest), cov_hard_knn (20% cases with the most 10-NN disagreement).
Models: UCS, XCS, RF, GB.  Every score uses the same calibration and test cases, so differences between scores are paired.

Option --calib  (writes score_calib_results.csv): does recalibrating the vote shares bring back the coverage of LAC and margin on hard cases?
   The calibration cases are split in two random halves.  Half A fits ONE temperature T (minimum log-loss, grid 0.05 to 50), half B gives the class-wise thresholds
   of every variant (so every variant has the same thresholds data and coverage stays valid).  Variants: aps_raw, aps_temp, lac_raw, lac_temp, margin_raw, margin_temp.
   Hard cases are defined once, on the RAW shares, so raw and temperature variants are scored on the same cases.
   If lac_temp / margin_temp cover the hard cases clearly better than lac_raw / margin_raw, poor calibration of the shares explains the loss; if not, it does not."""
import sys, os, time, numpy as np, pandas as pd

OUT = "score_calib_results.csv" if "--calib" in sys.argv else "score_results.csv"; ALPHA = 0.1; C_ES = 0.1; MODELS = ["UCS", "XCS", "RF", "GB"]

def aps_local(P, U):
    """randomised APS score of every label: mass of the labels ranked before it, plus U times its own share"""
    order = np.argsort(-P, axis=1, kind="stable"); Ps = np.take_along_axis(P, order, 1); cum = np.cumsum(Ps, 1) - Ps
    S = np.empty_like(P); np.put_along_axis(S, order, cum + U[:, None] * Ps, 1); return S

def lac_scores(P): return 1.0 - P

def margin_scores(P):
    n, K = P.shape; S = np.empty_like(P)
    for k in range(K):
        other = np.delete(P, k, axis=1).max(1) if K > 1 else np.zeros(n)
        S[:, k] = other - P[:, k]
    return S

TGRID = np.exp(np.linspace(np.log(0.05), np.log(50.0), 61))
def temp(P, T):
    Q = np.maximum(P, 1e-6) ** (1.0 / T); return Q / Q.sum(1, keepdims=True)
def fit_temperature(P, y):
    ll = [-np.log(temp(P, T)[np.arange(len(y)), y]).mean() for T in TGRID]; return TGRID[int(np.argmin(ll))]

def smooth(V, T, c):
    K = V.shape[1]; return (V + c * T / K) / (V.sum(1, keepdims=True) + c * T)

def qhat(s, a):
    n = len(s); return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def classwise_sets(Sc, yc, St):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; allq = qhat(s, ALPHA)
    q = np.array([qhat(s[yc == c], ALPHA) if (yc == c).sum() else allq for c in range(K)])
    return St <= q[None, :]

def summarise(sets, y, P, hard_knn):
    n = len(y); hit = sets[np.arange(n), y]; sz = sets.sum(1)
    hm = np.zeros(n, bool); hm[np.argsort(P.max(1), kind="stable")[: int(np.ceil(0.2 * n))]] = True
    return dict(coverage=hit.mean(), size=sz.mean(), share_single=(sz == 1).mean(), share_empty=(sz == 0).mean(),
                cov_hard_model=hit[hm].mean(), cov_hard_knn=hit[hard_knn].mean() if hard_knn.any() else np.nan)

def selftest():
    rng = np.random.RandomState(0); K = 4; n = 6000
    P = rng.dirichlet(np.ones(K) * 0.5, n); y = np.array([rng.choice(K, p=p) for p in P])       # well-calibrated shares
    ic, it = np.arange(0, 3000), np.arange(3000, n); Uc, Ut = rng.rand(len(ic)), rng.rand(len(it)); hk = np.zeros(len(it), bool); hk[:600] = True
    res = {}
    for tag, fc, ft in (("aps", aps_local(P[ic], Uc), aps_local(P[it], Ut)), ("lac", lac_scores(P[ic]), lac_scores(P[it])),
                        ("margin", margin_scores(P[ic]), margin_scores(P[it]))):
        sets = classwise_sets(fc, y[ic], ft); res[tag] = summarise(sets, y[it], P[it], hk)
        print(f"{tag:7s} coverage {res[tag]['coverage']:.3f}  size {res[tag]['size']:.2f}  single {res[tag]['share_single']:.2f}  empty {res[tag]['share_empty']:.2f}")
    S = aps_local(P[:5], rng.rand(5)); assert np.all(S >= 0) and np.all(S <= 1.0 + 1e-9), "APS scores must lie in [0, 1]"
    M = margin_scores(np.array([[0.7, 0.2, 0.1]])); assert np.allclose(M, [[-0.5, 0.5, 0.6]]), M          # winner negative, others positive
    for t in res: assert abs(res[t]["coverage"] - 0.9) < 0.03, f"{t}: class-wise coverage should be close to 0.9"
    assert res["lac"]["size"] <= res["aps"]["size"] + 0.05, "with calibrated shares LAC should not give longer sets than APS"
    # code check only: overconfident shares (true probability = 0.5 p + 0.5 / K); T must come out above 1. It does not show that calibration restores hard-case coverage (that is what --calib tests on real data)
    P2 = rng.dirichlet(np.ones(K) * 0.2, 12000); y2 = np.array([rng.choice(K, p=0.5 * p + 0.5 / K) for p in P2])
    ia, ib, it2 = np.arange(0, 3000), np.arange(3000, 6000), np.arange(6000, 12000); T = fit_temperature(P2[ia], y2[ia])
    out = {}
    for tag, Fc, Ft in (("lac_raw", P2[ib], P2[it2]), ("lac_temp", temp(P2[ib], T), temp(P2[it2], T))):
        sets = classwise_sets(lac_scores(Fc), y2[ib], lac_scores(Ft)); out[tag] = summarise(sets, y2[it2], P2[it2], np.zeros(len(it2), bool))
        print(f"{tag:9s} coverage {out[tag]['coverage']:.3f}  hard-case coverage {out[tag]['cov_hard_model']:.3f}  size {out[tag]['size']:.2f}")
    print("fitted T (above 1 expected for overconfident shares):", round(float(T), 2))
    assert T > 1.0, "temperature should be above 1 for overconfident shares"
    print("selftest OK")

def run_repeat(dname, seed, X, y, ntr, nca, models):
    import paper_experiment_v3 as P3, reviewer_tests as R
    from ucs_conformal_v2 import share
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import NearestNeighbors
    from rs_test_all import aps_from_P
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd                  # 10-NN hard cases, as in combined_test.py
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1); order = np.lexsort((np.random.RandomState(10_000 + seed).rand(len(yt)), dis))
    hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    rows = []; calib = "--calib" in sys.argv
    perm = np.random.RandomState(30_000 + seed).permutation(len(yc)); ia, ib = perm[: len(yc) // 2], perm[len(yc) // 2:]
    for name in models:
        Vc, Vt, Tm, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt)
        if calib:
            T = fit_temperature(Pc[ia], yc[ia]); Qc, Qt = temp(Pc, T), temp(Pt, T)
            for kind, Fc, Ft, kf in (("aps_raw", Pc, Pt, "aps"), ("aps_temp", Qc, Qt, "aps"), ("lac_raw", Pc, Pt, "lac"), ("lac_temp", Qc, Qt, "lac"),
                                     ("margin_raw", Pc, Pt, "margin"), ("margin_temp", Qc, Qt, "margin")):
                Sc, St = (aps_from_P(Fc, Uc), aps_from_P(Ft, Ut)) if kf == "aps" else ((lac_scores(Fc), lac_scores(Ft)) if kf == "lac" else (margin_scores(Fc), margin_scores(Ft)))
                rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, n_classes=K, T_fit=T if kind.endswith("temp") else np.nan,
                                 **summarise(classwise_sets(Sc[ib], yc[ib], St), yt, Pt, hard)))
            continue
        cands = [("aps", aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)), ("lac", lac_scores(Pc), lac_scores(Pt)), ("margin", margin_scores(Pc), margin_scores(Pt))]
        if name == "UCS": cands.insert(1, ("es_aps", aps_from_P(smooth(Vc, Tm, C_ES), Uc), aps_from_P(smooth(Vt, Tm, C_ES), Ut)))
        for kind, Sc, St in cands:
            rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, n_classes=K, **summarise(classwise_sets(Sc, yc, St), yt, Pt, hard)))
    return rows

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    import reviewer_tests as R
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
    try:                                                                                   # same APS as the paper? (information only)
        from rs_test_all import aps_from_P
        r_ = np.random.RandomState(1); Pq = r_.dirichlet(np.ones(4), 50); Uq = r_.rand(50)
        print("check: largest difference between this file's APS and aps_from_P:", float(np.abs(aps_local(Pq, Uq) - aps_from_P(Pq, Uq)).max()), flush=True)
    except Exception as e: print("check skipped:", str(e)[:100])
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}; done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    print(f"{len(ds)} datasets, {n} seeds, {len(done)} (dataset, seed, model) lines already in {OUT}", flush=True)
    if not ds: print("!! no dataset found: check the names you typed"); sys.exit()
    ran = 0
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True); ran += 1
    if ran == 0: print(f"Nothing to run: everything is already in {OUT}. Delete or rename that file to start again.")
    elif os.path.exists(OUT):
        o = pd.read_csv(OUT); print(f"{len(o)} lines in {OUT}")
        print(o.groupby(["model", "kind"])[["coverage", "size", "share_single", "share_empty", "cov_hard_model", "cov_hard_knn"]].mean().round(3).to_string())
