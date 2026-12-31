"""Rule-based conformal score in the spirit of CONFIDERAI (Narteni et al. 2025), built on RIPPER rules.  AN APPROXIMATION, to be presented as such.
Usage: python confiderai_test.py SEEDS [--extra] [dataset ...]     (binary datasets only; resumable; writes confiderai_results.csv)
       python confiderai_test.py --selftest                       (no data needed: checks the rule scores on a scikit-learn dataset)

What is the same as the original: the score of a label is built from the rules that predict it and cover the case, each rule weighted by its relevance
   R(r) = covering(r) * (1 - error(r))      (covering = share of the training cases of the rule's class that it covers; error = share of the cases it covers that are of the other class)
   score(x, y) = product over the rules predicting y that cover x of (1 - R(r)); a label with no covering rule gets the largest score, 1.
What is NOT the same: (1) the rules come from RIPPER (package wittgenstein), not from the proprietary Logic Learning Machine; (2) the geometric term
   (distance of the case to the bounds of the rule) and the overlap term of the original are NOT implemented; (3) one rule set per class, one-vs-rest.
Compared on the same splits and the same class-wise thresholds (alpha = 0.1) as the rest of the paper, for RIPPER only:
   rule_score   the score above            rule_score_tb   same, with ties between labels broken by the RIPPER probability (needed: see share_true_uncovered)
   aps_ripper   APS on the RIPPER probabilities (as in the paper)      lac_ripper   LAC on the same probabilities
Reported: coverage, set size, share of single-label sets, share of empty sets, coverage on the model's 20% least confident cases and on the 20% kNN-hard cases."""
import sys, os, re, time, numpy as np, pandas as pd

OUT = "confiderai_results.csv"; ALPHA = 0.1
_NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

def aps_local(P, U):
    order = np.argsort(-P, axis=1, kind="stable"); Ps = np.take_along_axis(P, order, 1); cum = np.cumsum(Ps, 1) - Ps
    S = np.empty_like(P); np.put_along_axis(S, order, cum + U[:, None] * Ps, 1); return S
def qhat(s, a):
    n = len(s); return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))
def classwise_sets(Sc, yc, St):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; allq = qhat(s, ALPHA)
    q = np.array([qhat(s[yc == c], ALPHA) if (yc == c).sum() else allq for c in range(K)]); return St <= q[None, :]
def summarise(sets, y, P, hard_knn):
    n = len(y); hit = sets[np.arange(n), y]; sz = sets.sum(1)
    hm = np.zeros(n, bool); hm[np.argsort(P.max(1), kind="stable")[: int(np.ceil(0.2 * n))]] = True
    return dict(coverage=hit.mean(), size=sz.mean(), share_single=(sz == 1).mean(), share_empty=(sz == 0).mean(),
                cov_hard_model=hit[hm].mean(), cov_hard_knn=hit[hard_knn].mean() if hard_knn.any() else np.nan)

def cond_ok(col, val):
    """a RIPPER condition on a binned feature: 'a - b', '<a' or '>a' (wittgenstein writes the bin as text)"""
    v = str(val).strip()
    if v.startswith("<"): return col < float(re.findall(_NUM, v)[0])
    if v.startswith(">"): return col > float(re.findall(_NUM, v)[0])
    a, b = [float(t) for t in re.findall(_NUM, v)[-2:]] if len(re.findall(_NUM, v)) >= 2 else (None, None)
    if a is None: raise ValueError("cannot read condition " + v)
    return (col >= a) & (col <= b)

def rule_cover(rule, df):
    """True where the case satisfies every condition of the rule (conditions are on the ORIGINAL feature values; the bin boundaries are read from the text)"""
    ok = np.ones(len(df), bool)
    for c in rule.conds: ok &= np.asarray(cond_ok(df[c.feature].values, c.val))
    return ok

class RipperRuleScore:
    """one RIPPER rule set per class (one-vs-rest); gives class probabilities (as reviewer_tests.RipperOvR) and the CONFIDERAI-like rule score"""
    def __init__(self, seed=0, prune_size=0.33, k=2): self.seed, self.prune_size, self.k = seed, prune_size, k
    def _df(self, X): return pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])])
    def fit(self, X, y):
        import wittgenstein as lw
        self.classes_ = np.unique(y); df = self._df(X); self.m_ = []; self.rel_ = []
        for c in self.classes_:
            m = lw.RIPPER(prune_size=self.prune_size, k=self.k, random_state=self.seed)
            try: m.fit(df, (y == c).astype(int), pos_class=1)
            except Exception: m = None
            self.m_.append(m); rel = []
            if m is not None:
                n_c = max(1, int((y == c).sum()))
                for r in m.ruleset_.rules:
                    cov = rule_cover(r, df); ncov = int(cov.sum())
                    if ncov == 0: rel.append(0.0); continue
                    err = float((y[cov] != c).mean()); rel.append((int((y[cov] == c).sum()) / n_c) * (1 - err))   # covering * (1 - error)
            self.rel_.append(np.array(rel))
        return self
    def predict_proba(self, X):
        df = self._df(X); S = np.zeros((len(X), len(self.classes_)))
        for j, m in enumerate(self.m_):
            if m is None: continue
            try: S[:, j] = np.asarray(m.predict_proba(df))[:, 1]
            except Exception: pass
        S = S + 1e-3; return S / S.sum(1, keepdims=True)
    def rule_scores(self, X):
        df = self._df(X); S = np.ones((len(X), len(self.classes_)))
        for j, m in enumerate(self.m_):
            if m is None: continue
            for r, R in zip(m.ruleset_.rules, self.rel_[j]):
                cov = rule_cover(r, df); S[cov, j] *= (1 - R)
        return S

def selftest():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    d = load_breast_cancer(); X, y = d.data[:, :8], d.target
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=200, stratify=y, random_state=0)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=150, stratify=yr, random_state=0)
    m = RipperRuleScore(0).fit(Xtr, ytr)
    # check 1: my reading of the rule text agrees with wittgenstein's own prediction of "covered by the rule set"
    df = m._df(Xt); own = np.asarray(m.m_[1].predict(df)).astype(bool)
    mine = np.zeros(len(Xt), bool)
    for r in m.m_[1].ruleset_.rules: mine |= rule_cover(r, df)
    print("share of test cases where my coverage differs from wittgenstein's prediction:", float((own != mine).mean()))
    Pc, Pt = m.predict_proba(Xc), m.predict_proba(Xt); Rc, Rt = m.rule_scores(Xc), m.rule_scores(Xt); rng = np.random.RandomState(0); Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    hard = np.zeros(len(yt), bool)
    print("share of calibration cases whose true label has no covering rule:", float((Rc[np.arange(len(yc)), yc] >= 1.0).mean()))
    for kind, Sc, St in (("rule_score", Rc, Rt), ("rule_score_tb", Rc + 1e-3 * (1 - Pc), Rt + 1e-3 * (1 - Pt)), ("aps_ripper", aps_local(Pc, Uc), aps_local(Pt, Ut)), ("lac_ripper", 1 - Pc, 1 - Pt)):
        print(kind, {k: round(float(v), 3) for k, v in summarise(classwise_sets(Sc, yc, St), yt, Pt, hard).items()})
    print("relevances of the rules of class 1:", np.round(m.rel_[1], 3))

def run_repeat(dname, seed, X, y, ntr, nca):
    import reviewer_tests as R
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)      # same calls as score_test.py
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1); order = np.lexsort((np.random.RandomState(10_000 + seed).rand(len(yt)), dis))
    hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    m = RipperRuleScore(seed).fit(Xtr, ytr); Pc, Pt = m.predict_proba(Xc), m.predict_proba(Xt)
    nrules = int(sum(len(r) for r in m.rel_))
    rows = []
    Rc, Rt = m.rule_scores(Xc), m.rule_scores(Xt); unc = float((Rc[np.arange(len(yc)), yc] >= 1.0).mean())      # share of calibration cases whose TRUE label has no covering rule
    TB = 1e-3                                                                                                      # tie-break: among labels with the same rule score, the one with the larger RIPPER probability comes first
    for kind, Sc, St in (("rule_score", Rc, Rt), ("rule_score_tb", Rc + TB * (1 - Pc), Rt + TB * (1 - Pt)), ("aps_ripper", aps_local(Pc, Uc), aps_local(Pt, Ut)), ("lac_ripper", 1 - Pc, 1 - Pt)):
        rows.append(dict(dataset=dname, seed=seed, model="RIPPER", kind=kind, n_classes=2, n_rules=nrules, share_true_uncovered=unc, **summarise(classwise_sets(Sc, yc, St), yt, Pt, hard)))
    return rows

if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    import reviewer_tests as R
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; wanted = [a for a in args[1:] if not a.startswith("--")]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted) and len(np.unique(v[1])) == 2}
    done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    print(f"{len(ds)} binary datasets: {', '.join(ds)}; {n} seeds; {len(done)} (dataset, seed) already in {OUT}", flush=True)
    if not ds: print("!! no binary dataset found: check the names you typed"); sys.exit()
    ran = 0
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            if (dname, seed) in done: continue
            t = time.time()
            try: rows = run_repeat(dname, seed, X, y, ntr, nca)
            except Exception as e: print(f"!! {dname} seed {seed} failed: {str(e)[:120]}", flush=True); continue
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True); ran += 1
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); print(f"{len(o)} lines in {OUT}")
        print(o.groupby("kind")[["coverage", "size", "share_single", "share_empty", "cov_hard_model", "cov_hard_knn", "n_rules", "share_true_uncovered"]].mean().round(3).to_string())
