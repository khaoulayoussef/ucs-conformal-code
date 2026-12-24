"""Three new ideas on the same splits and metrics as combined_test.py (one fit per model, three experiments).
Usage: python new_methods_test.py SEEDS [--extra] [--demo] [dataset ...]     (resumable; writes new_methods_results.csv)
Models: UCS, XCS, RF, GB.  s1 = ES-APS (UCS) or APS (other models);  s2 = SAPS (lambda 0.5).  Class-wise thresholds, alpha = 0.1.
EXPERIMENT 'alpha'  (COLA-style aggregation of scores, Xu et al. 2026): intersect the sets of s1 and s2 with levels a1 + a2 = alpha.
   Union bound: P(y not in C1 and C2) <= a1 + a2, per class.  methods:
   s1, s2          single scores, whole calibration set (the paper's way)
   s1_halfcal      s1 on the second half of the calibration set only (fair reference for the split version)
   inter_half      intersection, a1 = a2 = alpha/2, whole calibration set
   inter_cola      first half of the calibration set CHOOSES a1 in {0.02,0.04,0.06,0.08} (smallest mean intersection size);
                   second half calibrates the thresholds -> the choice is independent of the calibration data used (valid).
EXPERIMENT 'defer_exact'  (selection then calibration, in the spirit of Selective Conformal Risk Control, 2025): defer the 40% most conflicting cases.
   current         tau = 60% quantile of the conflict on the whole calibration set, thresholds from the kept calibration cases (the paper's rule: approximate)
   split_sel       tau from the first half, thresholds from the kept cases of the second half (tau independent of them -> exact for the kept cases)
   none            no deferral
EXPERIMENT 'isocal'  (calibrating the vote shares before APS; isotonic regression one-vs-rest, then normalised - Venn-Abers is the heavier relative):
   raw_full        APS on raw shares, whole calibration set;   raw_B  APS on raw shares, second half;   iso_B  APS on calibrated shares: calibrator fitted on the first half, thresholds on the second half."""
import sys, os, time, numpy as np, pandas as pd
import paper_experiment_v3 as P3
import reviewer_tests as R
from ucs_conformal_v2 import share, make_sets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.isotonic import IsotonicRegression
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import saps_scores, class_sets
from combined_test import metrics
OUT = "new_methods_results.csv"; ALPHA = R.ALPHA; MODELS = ["UCS", "XCS", "RF", "GB"]; F = 0.4; GRID = (0.02, 0.04, 0.06, 0.08)

def iso_calibrate(Pa, ya, Plist):
    K = Pa.shape[1]; cal = [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(Pa[:, c], (ya == c).astype(float)) for c in range(K)]
    out = []
    for P in Plist:
        Q = np.column_stack([cal[c].predict(P[:, c]) for c in range(K)]) + 1e-6; out.append(Q / Q.sum(1, keepdims=True))
    return out

def run_repeat(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rng2 = np.random.RandomState(10_000 + seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    perm = np.random.RandomState(30_000 + seed).permutation(len(yc)); A, B = perm[: len(yc) // 2], perm[len(yc) // 2:]
    rows = []
    for name in models:
        Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt)
        def add(exp, method, sets, mt=None):
            mt = np.ones(len(yt), bool) if mt is None else mt
            rows.append(dict(dataset=dname, seed=seed, model=name, exp=exp, method=method, n_classes=K, frac_kept=mt.mean(),
                             **metrics(sets, yt[mt], Pt[mt], hard[mt])))
        S1 = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1)) if name == "UCS" else (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))
        S2 = (saps_scores(Pc, Uc, 0.5), saps_scores(Pt, Ut, 0.5))
        # ---- experiment alpha
        add("alpha", "s1", make_sets(S1[0], yc, S1[1], ALPHA)); add("alpha", "s2", make_sets(S2[0], yc, S2[1], ALPHA))
        add("alpha", "s1_halfcal", make_sets(S1[0][B], yc[B], S1[1], ALPHA))
        add("alpha", "inter_half", make_sets(S1[0], yc, S1[1], ALPHA / 2) & make_sets(S2[0], yc, S2[1], ALPHA / 2))
        best, ba = None, ALPHA / 2
        for a1 in GRID:
            sz = (make_sets(S1[0][A], yc[A], S1[0][A], a1) & make_sets(S2[0][A], yc[A], S2[0][A], ALPHA - a1)).sum(1).mean()
            if best is None or sz < best - 1e-12: best, ba = sz, a1
        add("alpha", "inter_cola", make_sets(S1[0][B], yc[B], S1[1], ba) & make_sets(S2[0][B], yc[B], S2[1], ALPHA - ba))
        rows[-1]["chosen_a1"] = ba
        # ---- experiment defer_exact
        confc, conft = 1 - Pc.max(1), 1 - Pt.max(1)
        add("defer_exact", "none", class_sets(S1[0], yc, S1[1], np.ones(len(yc), bool), np.ones(len(yt), bool)))
        tau = np.quantile(confc, 1 - F); mc, mt = confc <= tau, conft <= tau
        if mc.sum() >= 10 and mt.sum() >= 5: add("defer_exact", "current", class_sets(S1[0], yc, S1[1], mc, mt), mt)
        tauA = np.quantile(confc[A], 1 - F); mcB = np.zeros(len(yc), bool); mcB[B] = confc[B] <= tauA; mtA = conft <= tauA
        if mcB.sum() >= 10 and mtA.sum() >= 5: add("defer_exact", "split_sel", class_sets(S1[0], yc, S1[1], mcB, mtA), mtA)
        # ---- experiment isocal
        add("isocal", "raw_full", make_sets(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), ALPHA))
        add("isocal", "raw_B", make_sets(aps_from_P(Pc[B], Uc[B]), yc[B], aps_from_P(Pt, Ut), ALPHA))
        Qb, Qt = iso_calibrate(Pc[A], yc[A], [Pc[B], Pt])
        add("isocal", "iso_B", make_sets(aps_from_P(Qb, Uc[B]), yc[B], aps_from_P(Qt, Ut), ALPHA))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); demo = "--demo" in args
    wanted = [a for a in args[1:] if not a.startswith("--")]; models = MODELS
    if demo:
        OUT = "new_methods_demo.csv"; models = ["UCS", "RF"]
        from sklearn.datasets import load_breast_cancer, load_wine
        d = load_breast_cancer(); w = load_wine()
        ds = {"breast_cancer": (d.data, d.target, 150, 100), "wine": (w.data, w.target, 70, 50)}
    else:
        allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
        if "--extra" in args:
            from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
        ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in models if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["model", "exp", "method"])[["accuracy_kept", "coverage", "size", "share_single", "acc_single", "cov_hard_knn"]].mean().round(3).to_string())
