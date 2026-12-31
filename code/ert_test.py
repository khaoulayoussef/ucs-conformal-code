"""ERT diagnostic of conditional coverage (Braun, Holzmuller, Jordan, Bach, ICML 2026, arXiv 2512.11779) for the conformal sets of the paper.
Usage: python ert_test.py SEEDS [--extra] [dataset ...]            (UCS, XCS, RF, GB; resumable; writes ert_results.csv)
       python ert_test.py SEEDS --rules [--extra] [dataset ...]    (UCS only, groups of rule_conditional_test.py; writes ert_rules_results.csv)
       python ert_test.py --selftest                               (no data needed)

What ERT does.  Z = 1 if the true label is in the set, else 0, for every test case.  A classifier h is trained to predict Z from the case (5-fold cross-validation,
so each case is scored by a classifier that did not see it).  If coverage were 0.9 everywhere, no classifier could beat the constant 0.9; if one does, coverage is not conditional.
   L1-ERT = mean over cases of sign(h - 0.9) * (Z - 0.9)      lower bound of E|P(Z=1 | x) - 0.9|   (the paper recommends L1 as default)
   L2-ERT = mean over cases of (0.9 - Z)^2 - (h - Z)^2        lower bound of E(P(Z=1 | x) - 0.9)^2
   over / under: L1-ERT split into the cases where h > 0.9 (over-coverage) and h < 0.9 (under-coverage).
These are LOWER BOUNDS and are noisy with few test cases.  So each configuration is also scored on NULL data: Z redrawn as independent Bernoulli(0.9) (3 draws, same cases, same classifier),
which shows what ERT reads when coverage IS conditional.  Compare ert_l1 with ert_l1_null, not with zero.
Differences from the paper: the classifier is scikit-learn's HistGradientBoosting (100 trees, 8 leaves, learning rate 0.05, not tuned), not LightGBM, so values are not comparable with theirs.
Inputs of the classifier: the case's attributes (standardised) and its two largest vote shares.
Variants (default mode): aps_class (class-wise thresholds, the paper's default), aps_conflict (one threshold per conflict bin, 5 equal-size bins of 1 - largest share), es_aps_class (UCS only).
Variants (--rules): class, conflict, rule  (as in rule_conditional_test.py).  Same splits as score_test.py / rule_conditional_test.py."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ALPHA = 0.1; MODELS = ["UCS", "XCS", "RF", "GB"]; NB = 5; NNULL = 3
OUT = "ert_rules_results.csv" if "--rules" in sys.argv else "ert_results.csv"

def oof_predict(F, Z, seed, nfold=5):
    """out-of-fold probability of Z=1; None if a class has fewer than nfold cases"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    Z = np.asarray(Z, int)
    if min(Z.sum(), (1 - Z).sum()) < nfold: return None
    h = np.empty(len(Z))
    for tr, va in StratifiedKFold(nfold, shuffle=True, random_state=seed).split(F, Z):
        clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1.0, random_state=seed).fit(F[tr], Z[tr])
        h[va] = clf.predict_proba(F[va])[:, 1]
    return h

def ert_from_h(h, Z, a=ALPHA):
    t = 1 - a; Z = np.asarray(Z, float); s = np.sign(h - t)
    l1 = s * (Z - t); over = np.where(h > t, Z - t, 0.0); under = np.where(h < t, t - Z, 0.0)
    return dict(ert_l1=l1.mean(), ert_l1_over=over.mean(), ert_l1_under=under.mean(), ert_l2=((t - Z) ** 2 - (h - Z) ** 2).mean())

def ert(F, Z, seed, rng):
    """ERT on the real indicators and on NULL indicators (independent Bernoulli(1 - alpha))"""
    nan = dict(ert_l1=np.nan, ert_l1_over=np.nan, ert_l1_under=np.nan, ert_l2=np.nan, ert_l1_null=np.nan, ert_l2_null=np.nan)
    h = oof_predict(F, Z, seed)
    if h is None: return nan
    out = ert_from_h(h, Z); n1, n2 = [], []
    for _ in range(NNULL):
        Zn = (rng.rand(len(Z)) < 1 - ALPHA).astype(int); hn = oof_predict(F, Zn, seed)
        if hn is not None: r = ert_from_h(hn, Zn); n1.append(r["ert_l1"]); n2.append(r["ert_l2"])
    out["ert_l1_null"] = float(np.mean(n1)) if n1 else np.nan; out["ert_l2_null"] = float(np.mean(n2)) if n2 else np.nan
    return out

def qhat(s, a):
    n = len(s)
    return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def sets_by_group(Sc, yc, St, gc, gt):
    s = Sc[np.arange(len(yc)), yc]; allq = qhat(s, ALPHA); q = {g: qhat(s[gc == g], ALPHA) for g in np.unique(gc)}
    thr = np.array([q.get(g, allq) for g in gt]); return St <= thr[:, None]

def features(Xt, Xtr, Pt):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ps = -np.sort(-Pt, axis=1)
    return np.column_stack([(Xt - mu) / sd, Ps[:, 0], Ps[:, 1] if Ps.shape[1] > 1 else np.zeros(len(Pt))])

def row(dname, seed, model, variant, K, sets, yt, F, rng):
    n = len(yt); Z = sets[np.arange(n), yt]
    return dict(dataset=dname, seed=seed, model=model, variant=variant, n_classes=K, n_test=n, coverage=Z.mean(), size=sets.sum(1).mean(), **ert(F, Z, seed, rng))

def selftest():
    rng = np.random.RandomState(0); n = 1000; X = rng.uniform(-1, 1, (n, 4))
    Z0 = (rng.rand(n) < 0.9).astype(int)                                         # conditional coverage holds
    p1 = np.where(X[:, 0] > 0, 0.99, 0.81); Z1 = (rng.rand(n) < p1).astype(int)   # true L1 gap 0.09, mean coverage 0.90
    r0 = ert(X, Z0, 0, rng); r1 = ert(X, Z1, 0, rng)
    for tag, r in (("conditional", r0), ("violated (true L1 gap 0.09)", r1)): print(f"{tag:30s}", {k: round(float(v), 4) for k, v in r.items()})
    assert abs(r0["ert_l1"]) < 0.03, "ERT should be near 0 when coverage is conditional"
    assert r1["ert_l1"] > 0.04, "ERT should detect a coverage gap of 0.09"
    assert r1["ert_l1"] < 0.12, "ERT is a lower bound: it must not exceed the true gap by much (noise only)"
    h = oof_predict(X, Z1, 1); r = ert_from_h(h, Z1); assert abs(r["ert_l1"] - (r["ert_l1_over"] + r["ert_l1_under"])) < 1e-12, "over + under must equal the total"
    assert oof_predict(X[:8], np.array([1, 1, 1, 1, 1, 1, 1, 0]), 0) is None, "too few cases of one class: no estimate"
    print("selftest OK")

def run_repeat(dname, seed, X, y, ntr, nca, models):
    import paper_experiment_v3 as P3, reviewer_tests as R
    from ucs_conformal_v2 import share
    from sklearn.model_selection import train_test_split
    from rs_test_all import aps_from_P
    import score_test as ST
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); rows = []; nrng = np.random.RandomState(50_000 + seed)
    for name in models:
        Vc, Vt, Tm, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt); F = features(Xt, Xtr, Pt)
        Sc, St = aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)
        conf_c, conf_t = 1 - Pc.max(1), 1 - Pt.max(1); edges = np.quantile(conf_c, np.linspace(0, 1, NB + 1)[1:-1])
        cands = [("aps_class", ST.classwise_sets(Sc, yc, St)), ("aps_conflict", sets_by_group(Sc, yc, St, np.searchsorted(edges, conf_c), np.searchsorted(edges, conf_t)))]
        if name == "UCS": cands.append(("es_aps_class", ST.classwise_sets(aps_from_P(ST.smooth(Vc, Tm, ST.C_ES), Uc), yc, aps_from_P(ST.smooth(Vt, Tm, ST.C_ES), Ut))))
        for variant, sets in cands: rows.append(row(dname, seed, name, variant, K, sets, yt, F, nrng))
    return rows

def run_repeat_rules(dname, seed, X, y, ntr, nca, iters, maxtest):
    import rule_conditional_test as RC
    from skExSTraCS import ExSTraCS
    from sklearn.model_selection import train_test_split
    rng = np.random.RandomState(seed); random.seed(seed); np.random.seed(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > maxtest:
        keep = rng.choice(len(yt), maxtest, replace=False); Xt, yt = Xt[keep], yt[keep]
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vc, dc = RC.votes_and_rule(m, Xc); Vt, dt = RC.votes_and_rule(m, Xt); classes = sorted(m.env.formatData.phenotypeList)
    yc_i = np.array([classes.index(v) for v in yc]); yt_i = np.array([classes.index(v) for v in yt]); K = len(classes)
    Pc, Pt = RC.share(Vc), RC.share(Vt); Uc, Ut = rng.rand(len(yc_i)), rng.rand(len(yt_i)); Sc, St = RC.aps(Pc, Uc), RC.aps(Pt, Ut)
    gr_c, gr_t = RC.groups_rule(dc, Pc.argmax(1), dt, Pt.argmax(1))
    conf_c, conf_t = 1 - Pc.max(1), 1 - Pt.max(1); edges = np.quantile(conf_c, np.linspace(0, 1, NB + 1)[1:-1])
    groups = {"class": (yc_i, yt_i), "conflict": (np.searchsorted(edges, conf_c), np.searchsorted(edges, conf_t)), "rule": (gr_c, gr_t)}
    F = features(Xt, Xtr, Pt); nrng = np.random.RandomState(50_000 + seed)
    return [row(dname, seed, "UCS", name, K, sets_by_group(Sc, yc_i, St, gc, gt), yt_i, F, nrng) for name, (gc, gt) in groups.items()]

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    import reviewer_tests as R
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; rules = "--rules" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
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
        if rules:
            import paper_experiment_v3 as P3
            iters = P3.ITERS.get(dname, 10000 if X.shape[1] >= 30 else 2000)
        for seed in range(n):
            todo = ["UCS"] if rules else MODELS
            todo = [m for m in todo if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time()
            try: rows = run_repeat_rules(dname, seed, X, y, ntr, nca, iters, R.MAXTEST) if rules else run_repeat(dname, seed, X, y, ntr, nca, todo)
            except Exception as e: print(f"!! {dname} seed {seed} failed: {str(e)[:150]}", flush=True); continue
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True); ran += 1
    if ran == 0: print(f"Nothing to run: everything is already in {OUT}. Delete or rename that file to start again.")
    elif os.path.exists(OUT):
        o = pd.read_csv(OUT); print(f"{len(o)} lines in {OUT}")
        print(o.groupby(["model", "variant"])[["coverage", "size", "ert_l1", "ert_l1_null", "ert_l1_over", "ert_l1_under", "ert_l2", "ert_l2_null"]].mean().round(3).to_string())
