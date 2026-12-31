"""Post-hoc calibration of the vote shares BEFORE the conformal step.
Usage: python calibration_test.py SEEDS [--extra] [dataset ...]      (resumable; writes calibration_results.csv)
         python calibration_test.py --selftest                        (no data needed, checks the calibrators)

Question: does a standard calibrator applied to the UCS/XCS vote shares give shorter valid sets than the paper's scores?
Fairness: the calibration cases are split in two halves.
   half A  -> fits the calibrator (temperature or isotonic)        half B -> conformal thresholds (class-wise, alpha = 0.1)
 Every method takes its conformal thresholds from half B only (sets are built and scored on the same test cases), so coverage stays valid and the comparison is equal:
   aps_half      APS on half B, raw shares (reference, same data as the calibrated variants)
   es_aps_half   ES-APS (c = 0.1) on half B, raw votes (UCS only, as in the paper)
   temp_fit      APS after one temperature T fitted on half A (minimum log-loss, grid search)
   iso_ovr       APS after isotonic regression one-vs-rest fitted on half A, shares renormalised
 Also reported: log-loss and Brier score of the shares on the test set (raw vs calibrated), to show whether calibration really improved.
Models: UCS, XCS (the two rule systems) and RF, GB for reference."""
import sys, os, time, numpy as np, pandas as pd

OUT = "calibration_results.csv"; ALPHA = 0.1; C_ES = 0.1; MODELS = ["UCS", "XCS", "RF", "GB"]
TGRID = np.exp(np.linspace(np.log(0.2), np.log(5.0), 41))
if "--wide" in sys.argv:        # wider temperature grid (0.05 to 50) and only UCS and XCS; results go to another file
    TGRID = np.exp(np.linspace(np.log(0.05), np.log(50.0), 61)); OUT = "calibration_results_wide.csv"; MODELS = ["UCS", "XCS"]

def temp(P, T):
    Q = np.maximum(P, 1e-6) ** (1.0 / T); return Q / Q.sum(1, keepdims=True)

def fit_temperature(P, y):
    ll = [-np.log(temp(P, T)[np.arange(len(y)), y]).mean() for T in TGRID]; return TGRID[int(np.argmin(ll))]

def fit_isotonic(P, y):
    from sklearn.isotonic import IsotonicRegression
    K = P.shape[1]; return [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(P[:, k], (y == k).astype(float)) for k in range(K)]

def apply_isotonic(models, P):
    Q = np.column_stack([m.predict(P[:, k]) for k, m in enumerate(models)]) + 1e-6; return Q / Q.sum(1, keepdims=True)

def logloss(P, y): return float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-6)).mean())
def brier(P, y): Y = np.eye(P.shape[1])[y]; return float(((P - Y) ** 2).sum(1).mean())

def smooth(V, T, c):
    K = V.shape[1]; return (V + c * T / K) / (V.sum(1, keepdims=True) + c * T)

def selftest():
    rng = np.random.RandomState(0); n, K = 3000, 3
    P = rng.dirichlet(np.ones(K) * 0.2, n); y = np.array([rng.choice(K, p=0.5 * p + 0.5 / K) for p in P])   # overconfident shares
    a, b = slice(0, 1500), slice(1500, n)
    T = fit_temperature(P[a], y[a]); iso = fit_isotonic(P[a], y[a])
    print("fitted T (should be > 1: shares too sharp):", round(T, 2))
    for tag, Q in (("raw", P[b]), ("temp", temp(P[b], T)), ("iso", apply_isotonic(iso, P[b]))):
        print(f"{tag:5s} logloss {logloss(Q, y[b]):.3f}  brier {brier(Q, y[b]):.3f}")
    assert T > 1.0 and logloss(temp(P[b], T), y[b]) < logloss(P[b], y[b]), "temperature should improve log-loss"
    print("selftest OK")

def run_repeat(dname, seed, X, y, ntr, nca, models):
    import paper_experiment_v3 as P3, reviewer_tests as R, defer_saps_test as D
    from ucs_conformal_v2 import share
    from sklearn.model_selection import train_test_split
    from rs_test_all import aps_from_P
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    perm = rng.permutation(len(yc)); ia, ib = perm[: len(yc) // 2], perm[len(yc) // 2:]      # A: fit calibrator, B: conformal
    rows = []
    for name in models:
        Vc, Vt, Tm, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt)
        T = fit_temperature(Pc[ia], yc[ia]); iso = fit_isotonic(Pc[ia], yc[ia])
        Qc_t, Qt_t = temp(Pc, T), temp(Pt, T); Qc_i, Qt_i = apply_isotonic(iso, Pc), apply_isotonic(iso, Pt)
        allt = np.ones(len(yt), bool); mb = np.zeros(len(yc), bool); mb[ib] = True
        variants = [("aps_half", Pc, Pt), ("temp_fit", Qc_t, Qt_t), ("iso_ovr", Qc_i, Qt_i)]
        if name == "UCS": variants.insert(1, ("es_aps_half", smooth(Vc, Tm, C_ES), smooth(Vt, Tm, C_ES)))   # ES-APS exists for UCS only, as in the paper
        for kind, Fc, Ft in variants:
            Sc, St = aps_from_P(Fc, Uc), aps_from_P(Ft, Ut)
            m = D.metrics(D.class_sets(Sc, yc, St, mb, allt), yt, Pt)
            rows.append(dict(dataset=dname, seed=seed, model=name, kind=kind, n_classes=K, T_fit=T if kind == "temp_fit" else np.nan,
                             logloss=logloss(Ft if kind in ("temp_fit", "iso_ovr") else Pt, yt),
                             brier=brier(Ft if kind in ("temp_fit", "iso_ovr") else Pt, yt), **m))
    return rows

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    import reviewer_tests as R
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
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
