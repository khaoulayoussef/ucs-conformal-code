"""Rule-conditional conformal prediction for UCS: coverage that holds for the cases explained by the same rule.
Usage: python rule_conditional_test.py SEEDS [--extra] [dataset ...]     (resumable; writes rule_conditional_results.csv)
       python rule_conditional_test.py --demo                            (small run on sklearn data, no other files needed)

Idea. UCS explains each prediction with the rules that match the case. For a case x, the DOMINANT RULE is the matching rule with the
largest weight (fitness * numerosity). It depends on x only (not on the label), so thresholds computed inside a group of cases that
share the same dominant rule give coverage >= 1 - alpha inside that group (split conformal, Mondrian by group).
Rules with too few calibration cases (< MIN_G) are merged into one group per predicted class, so each group has enough cases.

Three ways to build the thresholds (same scores = APS, same calibration cases, alpha = 0.1):
   class     one threshold per true class (the paper's default)
   conflict  one threshold per conflict bin (1 - largest vote share, 5 equal-size bins)   [group-wise baseline of the paper]
   rule      one threshold per dominant-rule group                                         [new]
Every method is then CHECKED on the same rule groups and on the classes, so we see what each guarantee does not give.
Reported per method: overall coverage, mean set size, singleton share, coverage of the worst rule group (>= MIN_T test cases),
mean absolute gap to 0.90 over rule groups (weighted by group size), worst-class coverage, number of groups.
Not implemented: the ERT diagnostic of Braun et al. (ICML 2026). This script measures group coverage directly; add ERT only after reading that paper."""
import sys, os, time, random, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
OUT = "rule_conditional_results.csv"; ALPHA = 0.1; MIN_G = 20; MIN_T = 15; NB = 5

def qhat(s, a):
    n = len(s)
    if n == 0: return np.inf
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def aps(P, U):
    order = np.argsort(-P, axis=1); Ps = np.take_along_axis(P, order, 1); cum = np.cumsum(Ps, 1) - Ps
    S = np.empty_like(P); np.put_along_axis(S, order, cum + U[:, None] * Ps, 1); return S

def votes_and_rule(m, X):
    """vote shares input V (n x K) and the index of the dominant matching rule (-1 if none)"""
    classes = sorted(m.env.formatData.phenotypeList); V = np.zeros((len(X), len(classes))); dom = -np.ones(len(X), int)
    for i, x in enumerate(X):
        m.population.makeEvalMatchSet(m, x); best = -1.0
        for ref in m.population.matchSet:
            cl = m.population.popSet[ref]; c = classes.index(cl.phenotype)
            w = cl.fitness * cl.numerosity; V[i, c] += w * m.env.formatData.classPredictionWeights[cl.phenotype]
            if w > best: best, dom[i] = w, ref
        m.population.clearSets()
    return V, dom

def share(V):
    s = V.sum(1, keepdims=True); K = V.shape[1]
    return np.where(s > 0, V / np.maximum(s, 1e-12), 1.0 / K)

def groups_rule(dom_c, pred_c, dom_t, pred_t):
    """group key per case: dominant rule if it has >= MIN_G calibration cases, else ('other', predicted class)"""
    cnt = pd.Series(dom_c).value_counts(); big = set(cnt[cnt >= MIN_G].index) - {-1}
    key = lambda d, p: int(d) if d in big else -(int(p) + 2)       # negative keys: merged groups
    return np.array([key(d, p) for d, p in zip(dom_c, pred_c)]), np.array([key(d, p) for d, p in zip(dom_t, pred_t)])

def sets_by_group(Sc, yc, St, gc, gt):
    s = Sc[np.arange(len(yc)), yc]; allq = qhat(s, ALPHA); q = {g: qhat(s[gc == g], ALPHA) for g in np.unique(gc)}
    thr = np.array([q.get(g, allq) for g in gt]); return St <= thr[:, None]

def evaluate(sets, yt, gr_t, P):
    n = len(yt); hit = sets[np.arange(n), yt]; sz = sets.sum(1); out = dict(coverage=hit.mean(), size=sz.mean(), share_single=(sz == 1).mean())
    gs = [g for g in np.unique(gr_t) if (gr_t == g).sum() >= MIN_T]
    if gs:
        cov = np.array([hit[gr_t == g].mean() for g in gs]); w = np.array([(gr_t == g).sum() for g in gs], float)
        out.update(worst_rule_group=cov.min(), gap_rule_groups=float((w * np.abs(cov - (1 - ALPHA))).sum() / w.sum()), n_eval_groups=len(gs))
    cl = [c for c in np.unique(yt) if (yt == c).sum() >= 5]
    out["worst_class"] = min(hit[yt == c].mean() for c in cl) if cl else np.nan
    return out

def run_repeat(dname, seed, X, y, ntr, nca, iters, maxtest=400):
    from skExSTraCS import ExSTraCS
    from sklearn.model_selection import train_test_split
    rng = np.random.RandomState(seed); random.seed(seed); np.random.seed(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > maxtest:
        keep = rng.choice(len(yt), maxtest, replace=False); Xt, yt = Xt[keep], yt[keep]
    m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)
    Vc, dc = votes_and_rule(m, Xc); Vt, dt = votes_and_rule(m, Xt); classes = sorted(m.env.formatData.phenotypeList)
    yc_i = np.array([classes.index(v) for v in yc]); yt_i = np.array([classes.index(v) for v in yt]); K = len(classes)
    Pc, Pt = share(Vc), share(Vt); Uc, Ut = rng.rand(len(yc_i)), rng.rand(len(yt_i)); Sc, St = aps(Pc, Uc), aps(Pt, Ut)
    gr_c, gr_t = groups_rule(dc, Pc.argmax(1), dt, Pt.argmax(1))
    conf_c, conf_t = 1 - Pc.max(1), 1 - Pt.max(1); edges = np.quantile(conf_c, np.linspace(0, 1, NB + 1)[1:-1])
    gcf_c, gcf_t = np.searchsorted(edges, conf_c), np.searchsorted(edges, conf_t)
    methods = {"class": (yc_i, yt_i, K), "conflict": (gcf_c, gcf_t, NB), "rule": (gr_c, gr_t, len(np.unique(gr_c)))}
    rows = []; acc = (Pt.argmax(1) == yt_i).mean(); n_rules = len(m.population.popSet)
    for name, (gc, gt, ng) in methods.items():
        sets = sets_by_group(Sc, yc_i, St, gc, gt)
        rows.append(dict(dataset=dname, seed=seed, method=name, n_groups=ng, n_rules=n_rules, accuracy=acc, n_classes=K, **evaluate(sets, yt_i, gr_t, Pt)))
    return rows

def demo():
    from sklearn.datasets import load_wine, load_breast_cancer
    allrows = []
    for nm, loader, iters in (("wine", load_wine, 3000), ("breast_cancer", load_breast_cancer, 3000)):
        d = loader(); X, y = d.data, d.target; X = (X - X.min(0)) / (np.ptp(X, 0) + 1e-9)
        for seed in range(2):
            t = time.time(); allrows += run_repeat(nm, seed, X, y, int(0.5 * len(y)), int(0.25 * len(y)), iters); print(nm, seed, f"{time.time()-t:.0f}s", flush=True)
    print(pd.DataFrame(allrows).groupby(["dataset", "method"])[["coverage", "size", "worst_rule_group", "gap_rule_groups", "worst_class", "n_groups"]].mean().round(3))

if __name__ == "__main__":
    if "--demo" in sys.argv: demo(); sys.exit()
    import paper_experiment_v3 as P3, reviewer_tests as R
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}; done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for dname, (X, y, ntr, nca) in ds.items():
        p = X.shape[1]; iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
        for seed in range(n):
            if (dname, seed) in done: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, iters, R.MAXTEST)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
