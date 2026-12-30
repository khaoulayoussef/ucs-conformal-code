"""Confirmation experiment. Everything below was fixed BEFORE the run (29 Dec 2026).
Usage:  python confirm_test.py --demo              quick check on a practice dataset (never used in the analysis)
        python confirm_test.py --tabpfn            full run: 30 new datasets x 2 splits (resumable; writes confirm_results.csv)
        python confirm_test.py analyze             final answer (writes confirm_summary.csv)
Data: 20 genotype features (0/1/2), 2,200 cases, classes 50/50 by design. The label depends ONLY on an interaction: no single feature
(and, for 3-way data, no pair) carries any information alone.  10 datasets 2-way, 14 datasets 3-way, 6 datasets with two different 2-way groups (half of the cases each).
Method: UCS nu=10, N=1000, 30,000 iterations, ES-APS (c=0.1). Rivals: tuned RF, GB, MLP and TabPFN v2, with APS. Class-wise thresholds, alpha=0.1.
QUESTION 1 (list size): UCS minus TabPFN, mean per dataset, margin 0.05 labels.
   (a) not worse:  upper end of the 90% interval below +0.05     (b) equal: the whole 90% interval inside (-0.05, +0.05).
   Valid only if both methods have mean coverage of at least 0.89.
QUESTION 2 (rules): share of the true features among the top features of the UCS rules. Yes if the 95% interval over datasets is above 0.80.
SECONDARY: UCS against tuned RF, GB, MLP on size (Wilcoxon over datasets, Holm over 3); feature search by RF, GB and MLP (permutation importance; not computed for TabPFN, too slow)."""
import sys, os, time, random, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
MARGIN, P, NTR, NCA, NTE, SEEDS = 0.05, 20, 800, 400, 1000, 2
DESIGN = [("2way", h) for h in (0.1, 0.2, 0.3, 0.4, 0.4)] * 2 + [("3way", h) for h in (0.2, 0.2, 0.3, 0.3, 0.4, 0.4, 0.4)] * 2 + [("het", h) for h in (0.3, 0.4, 0.4)] * 2
DEMO = "--demo" in sys.argv; TABPFN = "--tabpfn" in sys.argv

def penetrance(rng, k, h2):
    """random table P(y=1 | genotypes) of k features: 0.5 on average for every value of every smaller group of features; heritability h2"""
    for _ in range(100000):
        maf = rng.uniform(0.2, 0.5, k); w = [np.array([(1 - m) ** 2, 2 * m * (1 - m), m * m]) for m in maf]
        G = rng.normal(size=(3,) * k)
        for ax in range(k): G = G - np.expand_dims(np.tensordot(G, w[ax], axes=(ax, 0)), ax)
        W = w[0]
        for v in w[1:]: W = np.multiply.outer(W, v)
        s = np.sqrt(h2 * 0.25 / (W * G ** 2).sum())
        if np.abs(s * G).max() <= 0.5: return maf, 0.5 + s * G
    raise RuntimeError("no table found")

def make(i):
    """dataset i -> X, y, list of true feature groups, best possible accuracy"""
    kind, h2 = DESIGN[i % len(DESIGN)]; rng = np.random.RandomState(20261229 + 1000 * i); n = NTR + NCA + NTE
    k = 3 if kind == "3way" else 2; ng = 2 if kind == "het" else 1; pos = rng.permutation(P)[: k * ng].reshape(ng, k)
    maf = rng.uniform(0.05, 0.5, P); tabs = []
    for g in pos: m, T = penetrance(rng, k, h2); maf[g] = m; tabs.append(T)
    X = rng.binomial(2, maf, size=(n, P)); which = rng.randint(ng, size=n); each = np.stack([T[tuple(X[:, g].T)] for g, T in zip(pos, tabs)])
    y = (rng.rand(n) < each[which, np.arange(n)]).astype(int); pr = each.mean(0)
    return X.astype(float), y, [tuple(sorted(int(v) for v in g)) for g in pos], np.maximum(pr, 1 - pr).mean()

def run(i, seed):
    from sens_test import votes
    from ucs_conformal_v2 import share
    from rs_test_all import aps_from_P, es_aps
    from defer_saps_test import class_sets
    from skExSTraCS import ExSTraCS
    t0 = time.time(); say = lambda msg: print(f"     {time.time() - t0:5.0f}s  {msg}", flush=True)
    say("UCS: learning the rules ..."); X, y, groups, best = make(i); true = set(sum(groups, ())); nt = len(true); pairs = [c for g in groups for c in itertools.combinations(g, 2)]
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=NTR, stratify=y, random_state=seed); Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=NCA, stratify=yr, random_state=seed)
    rng = np.random.RandomState(seed); Uc, Ut = rng.rand(NCA), rng.rand(NTE); on = np.ones(NCA, bool); ont = np.ones(NTE, bool); rows = []
    top = lambda imp: len(true & set(np.argsort(-np.asarray(imp), kind="stable")[:nt].tolist())) / nt
    def add(name, Sc, St, Pt, **kw):
        S = class_sets(Sc, yc, St, on, ont); hit = S[np.arange(NTE), yt]; hard = np.zeros(NTE, bool); hard[np.argsort(Pt.max(1), kind="stable")[: NTE // 5]] = True
        rows.append(dict(dataset=i, kind=DESIGN[i % len(DESIGN)][0], h2=DESIGN[i % len(DESIGN)][1], seed=seed, model=name, best_possible_acc=best, accuracy=(Pt.argmax(1) == yt).mean(),
                         coverage=hit.mean(), size=S.sum(1).mean(), single=(S.sum(1) == 1).mean(), cov_hard_own=hit[hard].mean(), **kw))
    random.seed(seed); np.random.seed(seed); m = ExSTraCS(learning_iterations=2000 if DEMO else 30000, N=1000, nu=10, random_state=seed).fit(Xtr, ytr)
    pop = m.population.popSet; w = np.zeros(P); W = np.zeros((P, P))
    for c in pop:
        v = c.fitness * c.numerosity; a = sorted(c.specifiedAttList); w[a] += v
        for p, q in itertools.combinations(a, 2): W[p, q] += v
    found = sorted(itertools.combinations(range(P), 2), key=lambda t: -W[t])[: len(pairs)]; full, rnd, ln = [], [], []; r2 = np.random.RandomState(seed)
    for x in Xt:
        m.population.makeEvalMatchSet(m, x); M = [pop[r] for r in m.population.matchSet]; m.population.clearSets()
        if not M: full.append(0); rnd.append(0); continue
        a = set(max(M, key=lambda c: c.fitness * c.numerosity).specifiedAttList); b = set(r2.permutation(P)[: len(a)].tolist()); ln.append(len(a))
        full.append(any(a >= set(g) for g in groups)); rnd.append(any(b >= set(g) for g in groups))
    Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
    extra = dict(features_found=top(w), pairs_found=len(set(found) & set(pairs)) / len(pairs), top_rule_full_group=np.mean(full), random_rule_full_group=np.mean(rnd), top_rule_length=np.mean(ln), n_rules=len(pop))
    add("UCS_es_aps", es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1), Pt, **extra); add("UCS_aps", aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt)
    cv = lambda est, grid: GridSearchCV(est, grid, cv=3, n_jobs=1)
    mods = [("RF_tuned", cv(RandomForestClassifier(300, random_state=seed), {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]})),
            ("GB_tuned", cv(GradientBoostingClassifier(random_state=seed), {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [1, 2, 3, 5]})),
            ("MLP_tuned", cv(make_pipeline(StandardScaler(), MLPClassifier(max_iter=800, random_state=seed)),
                             {"mlpclassifier__hidden_layer_sizes": [(32,), (64, 64), (128, 128)], "mlpclassifier__alpha": [1e-4, 1e-2], "mlpclassifier__learning_rate_init": [1e-3, 3e-3]}))]
    if TABPFN:
        from interaction_test import tabpfn_model
        mods.append(("TabPFN", tabpfn_model(seed)))
        import torch; say("TabPFN will use the " + ("graphics card" if torch.cuda.is_available() else "processor (slower)"))
    for name, mod in mods:
        say(name + " ..."); mod.fit(Xtr, ytr); e = getattr(mod, "best_estimator_", mod); pc, pt = e.predict_proba(Xc), e.predict_proba(Xt)
        imp = None if name == "TabPFN" else permutation_importance(e, Xc, yc, n_repeats=5, random_state=seed, scoring="accuracy").importances_mean
        add(name, aps_from_P(pc, Uc), aps_from_P(pt, Ut), pt, features_found=np.nan if imp is None else top(imp))
    say("finished")
    return rows

def analyze(path="confirm_results.csv"):
    from scipy import stats
    o = pd.read_csv(path); pd.set_option("display.width", 250); D = o.groupby(["model", "dataset"]).mean(numeric_only=True); nd = o.dataset.nunique(); bar = "=" * 78
    print(o.groupby(["kind", "model"])[["accuracy", "coverage", "size", "single", "cov_hard_own", "features_found", "pairs_found", "top_rule_full_group", "random_rule_full_group"]].mean().round(3).to_string())
    short = o.groupby(["dataset", "model"]).size().min(); print(f"\nDatasets: {nd} of {len(DESIGN)}; splits per dataset: at least {short} of {SEEDS}")
    if nd < len(DESIGN) or short < SEEDS or "TabPFN" not in set(o.model): print("!! NOT COMPLETE: do not use this as the final answer.")
    ci = lambda v, lev: stats.t.interval(lev, len(v) - 1, v.mean(), stats.sem(v)); U = D.loc["UCS_es_aps"]; print(bar)
    if "TabPFN" in set(o.model):
        B = D.loc["TabPFN"]; d = (U["size"] - B["size"]).dropna(); lo, hi = ci(d, 0.90); okc = min(U.coverage.mean(), B.coverage.mean()) >= 0.89
        print(f"QUESTION 1. UCS minus TabPFN, list size: {d.mean():+.3f} labels, 90% interval [{lo:+.3f}, {hi:+.3f}], margin {MARGIN}")
        print(f"   coverage UCS {U.coverage.mean():.3f}, TabPFN {B.coverage.mean():.3f} -> comparison valid: {'YES' if okc else 'NO'}")
        print(f"   (a) UCS not worse than TabPFN: {'YES' if okc and hi < MARGIN else 'NOT SHOWN'}    (b) equal: {'YES' if okc and hi < MARGIN and lo > -MARGIN else 'NOT SHOWN'}")
        print(f"   accuracy UCS {U.accuracy.mean():.3f}, TabPFN {B.accuracy.mean():.3f}")
    f = U.features_found; lo, hi = ci(f, 0.95) if f.std() > 0 else (f.mean(), f.mean())
    print(f"QUESTION 2. True features found by the UCS rules: {f.mean():.3f}, 95% interval [{lo:.3f}, {min(hi, 1):.3f}] -> {'YES' if lo > 0.80 else 'NOT SHOWN'} (bar 0.80)"); print(bar)
    out = []
    for b in ("RF_tuned", "GB_tuned", "MLP_tuned", "TabPFN"):
        if b not in set(o.model): continue
        B = D.loc[b]; d = (U["size"] - B["size"]).values; g = (U.features_found - B.features_found).values
        out.append(dict(rival=b, size_diff=d.mean(), ucs_shorter=int((d < 0).sum()), p_size=stats.wilcoxon(d).pvalue if np.any(d) else 1.0, acc_diff=(U.accuracy - B.accuracy).mean(),
                        features_ucs=U.features_found.mean(), features_rival=B.features_found.mean(), p_features=np.nan if np.isnan(g).any() else (stats.wilcoxon(g).pvalue if np.any(g) else 1.0)))
    R = pd.DataFrame(out); s = R[R.rival != "TabPFN"].sort_values("p_size"); h = np.minimum(1, np.maximum.accumulate(s.p_size.values * np.arange(len(s), 0, -1))); R.loc[s.index, "p_size_holm"] = h
    print("Secondary (negative size_diff = UCS lists shorter):"); print(R.round(4).to_string(index=False)); R.to_csv("confirm_summary.csv", index=False)

if __name__ == "__main__":
    if "analyze" in sys.argv: analyze(*[a for a in sys.argv[2:] if a.endswith(".csv")]); sys.exit()
    print("Started. Loading the libraries ...", flush=True); OUT = "confirm_demo.csv" if DEMO else "confirm_results.csv"; done = set()
    todo = [(900 + 10, 0)] if DEMO else [(i, s) for s in range(SEEDS) for i in range(len(DESIGN))]
    if DEMO and os.path.exists(OUT): os.remove(OUT)
    if not DEMO and not TABPFN: print("Add --tabpfn : the main question compares UCS with TabPFN."); sys.exit()
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for n, (i, s) in enumerate(todo, 1):
        if (i, s) in done: continue
        t = time.time(); rows = run(i, s); pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"[{n}/{len(todo)}] dataset {i} split {s} done in {time.time() - t:.0f}s", flush=True)
    if DEMO: print(pd.read_csv(OUT)[["model", "accuracy", "coverage", "size", "features_found"]].round(3).to_string(index=False)); print("DEMO OK: the script works. These numbers mean nothing.")
    else: print("ALL DONE. Now run:  python confirm_test.py analyze")
