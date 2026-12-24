"""REVIEWER-ROUND EXPERIMENTS (A + B + C in one resumable script).
 A  independent hard cases: the 20% test cases whose 10 nearest training neighbours disagree most with the true label
    (same cases for every model -> no circularity), plus worst-slice coverage (wsc) and size-stratified coverage (ssc).
 B  tuned baselines: every model gets a small grid chosen on a validation part of the training set; new baselines
    GB (LightGBM), DT (decision tree), RIPPER (one-vs-rest rule learner). 'default' = the paper's settings.
 C  extra datasets (--extra): 8 more OpenML sets, 3 of them large.
Splits and random numbers are IDENTICAL to paper_experiment_v3.py (same seed -> same train/cal/test), so results can be paired.
Usage:  python reviewer_tests.py SEEDS [--extra] [--tuning default|tuned|both] [dataset ...]
Examples: python reviewer_tests.py 30                (12 original datasets, default + tuned)
          python reviewer_tests.py 30 --extra        (original + 8 extra)
          python reviewer_tests.py 2 wine iris       (quick test)
Output: reviewer_results.csv (appended after every dataset/seed; rerun the same command to continue)."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterGrid
import paper_experiment_v3 as P3
from ucs_conformal_v2 import *          # get_datasets, votes, share, make_sets, metrics, CONFLICT, ExSTraCS, train_test_split
from rs_test_all import aps_from_P, es_aps
from more_datasets import get_new_datasets
OUT = "reviewer_results.csv"; ALPHA = 0.1; MAXTEST = P3.MAX_TEST_
BASE = ["UCS", "XCS", "LR", "kNN", "SVM", "RF", "MLP", "GB", "DT", "RIPPER"]     # XCS: default settings only (too slow to tune)

class RipperOvR:
    """RIPPER (package wittgenstein) is binary: one rule set per class (one-vs-rest); class score = rule-set probability."""
    def __init__(self, prune_size=0.33, k=2, random_state=0): self.prune_size, self.k, self.random_state = prune_size, k, random_state
    def fit(self, X, y):
        import wittgenstein as lw
        self.classes_ = np.unique(y); df = pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])]); self.m_ = []
        for c in self.classes_:
            m = lw.RIPPER(prune_size=self.prune_size, k=self.k, random_state=self.random_state)
            try: m.fit(df, (y == c).astype(int), pos_class=1)
            except Exception: m = None
            self.m_.append(m)
        return self
    def predict_proba(self, X):
        df = pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])]); S = np.zeros((len(X), len(self.classes_)))
        for j, m in enumerate(self.m_):
            if m is None: continue
            try: S[:, j] = np.asarray(m.predict_proba(df))[:, 1]
            except Exception: pass
        S = S + 1e-3; return S / S.sum(1, keepdims=True)

def build(name, p, seed):
    if name == "LR":  return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p))
    if name == "kNN": return make_pipeline(StandardScaler(), KNeighborsClassifier(**p))
    if name == "SVM": return make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed, **p))
    if name == "RF":  return RandomForestClassifier(random_state=seed, **p)
    if name == "MLP": return make_pipeline(StandardScaler(), MLPClassifier(max_iter=1000, random_state=seed, **p))
    if name == "GB":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1, **p)
    if name == "DT":  return DecisionTreeClassifier(random_state=seed, **p)
    if name == "RIPPER": return RipperOvR(random_state=seed, **p)
GRIDS = {
    "LR":  [dict(C=c) for c in (0.01, 0.1, 1, 10, 100)],
    "kNN": [dict(n_neighbors=k, weights=w) for k in (3, 5, 9, 15) for w in ("uniform", "distance")],
    "SVM": [dict(C=c, gamma=g) for c in (0.3, 1, 3, 10) for g in ("scale", 0.01, 0.1)],
    "RF":  [dict(n_estimators=200, min_samples_leaf=l, max_features=f) for l in (1, 3, 5) for f in ("sqrt", 0.5)],
    "MLP": [dict(hidden_layer_sizes=h, alpha=a) for h in ((32,), (64,)) for a in (1e-4, 1e-2, 1.0)],
    "GB":  [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc, n_estimators=100) for nl in (4, 8, 16) for lr in (0.05, 0.1) for mc in (5, 20)],
    "DT":  [dict(max_depth=d, min_samples_leaf=l) for d in (3, 5, 8, None) for l in (1, 5, 10)],
    "RIPPER": [dict(prune_size=s) for s in (0.2, 0.33, 0.5)],
    "UCS": [dict(N=n, nu=v) for n in (500, 1000) for v in (1, 10)],
}
DEFAULT = {"GB": {}, "DT": {}, "RIPPER": {}}      # defaults of the three NEW baselines; the other defaults come from paper_experiment_v3.run_model

def fit_predict(name, p, seed, Xtr, ytr, Xs, iters, K):
    """returns ([V for each X in Xs], T). V = votes (UCS) or class probabilities, always K columns."""
    random.seed(seed); np.random.seed(seed)
    if name == "UCS":
        m = ExSTraCS(learning_iterations=iters, N=p["N"], nu=p["nu"], random_state=seed).fit(Xtr, ytr)
        return [votes(m, X) for X in Xs], float(np.median(votes(m, Xtr).sum(1)))
    m = build(name, p, seed).fit(Xtr, ytr); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_; out = []
    for X in Xs:
        Pm = np.zeros((len(X), K)); Pm[:, cl] = m.predict_proba(X); out.append(Pm)
    return out, None
def tune(name, seed, Xtr, ytr, iters, K):
    try: A, B, ya, yb = train_test_split(Xtr, ytr, test_size=0.3, stratify=ytr, random_state=seed)
    except ValueError: A, B, ya, yb = train_test_split(Xtr, ytr, test_size=0.3, random_state=seed)
    best, bp = -1, GRIDS[name][0]
    for p in GRIDS[name]:
        try: (V,), _ = fit_predict(name, p, seed, A, ya, [B], iters, K)
        except Exception: continue
        acc = (V.argmax(1) == yb).mean()
        if acc > best + 1e-12: best, bp = acc, p
    return bp

def wsc(Z, hit, dirs, delta=0.2):
    """worst-slice coverage: smallest coverage over windows holding 20% of the test cases along 200 random directions (same directions for all models)."""
    w = max(5, int(np.ceil(delta * len(hit)))); worst = 1.0
    for v in dirs:
        h = hit[np.argsort(Z @ v)].astype(float); cs = np.concatenate([[0.0], np.cumsum(h)]); worst = min(worst, ((cs[w:] - cs[:-w]) / w).min())
    return worst
def ssc(sz, hit):
    """size-stratified coverage: worst coverage among set-size groups {1, 2, 3+} that hold at least 5% of the test cases."""
    vals = [hit[g].mean() for g in (sz == 1, sz == 2, sz >= 3) if g.sum() >= max(10, 0.05 * len(hit))]
    return min(vals) if vals else np.nan

def run_repeat(dname, seed, X, y, ntr, nca, pairs):
    K = len(np.unique(y)); p = X.shape[1]; rng = np.random.RandomState(seed)
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)                 # fixed rule for extra datasets: >=30 features -> same as dermatology
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST:
        keep = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    rng2 = np.random.RandomState(10_000 + seed)                              # separate stream: never disturbs the paired randomisation above
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Ztr, Zt = (Xtr - mu) / sd, (Xt - mu) / sd
    idx = NearestNeighbors(n_neighbors=min(10, len(Ztr))).fit(Ztr).kneighbors(Zt, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1)                              # local label disagreement: a property of the DATA, not of any model
    order = np.lexsort((rng2.rand(len(yt)), dis)); hard = np.zeros(len(yt), bool); hard[order[-int(np.ceil(0.2 * len(yt))):]] = True
    dirs = rng2.randn(200, Zt.shape[1]); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rows = []
    for name, tuning in pairs:
        t0 = time.time(); bp = ""
        if tuning == "default" and name in P3.MODELS: Vc, Vt, T, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname)
        else:
            if tuning == "tuned": prm = tune(name, seed, Xtr, ytr, iters, K)
            else: prm = DEFAULT[name]
            bp = str(prm); (Vc, Vt), T = fit_predict(name, prm, seed, Xtr, ytr, [Xc, Xt], iters, K)
        fit_s = time.time() - t0; Pc, Pt = share(Vc), share(Vt); acc = (Pt.argmax(1) == yt).mean(); conflict = Pt.max(1) < CONFLICT
        lc = Pt.max(1) <= np.quantile(Pt.max(1), 0.2)
        S = {"std": (1 - Pc, 1 - Pt), "aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))}
        if name == "UCS": S["es_aps"] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1))
        for method, (Sc, St) in S.items():
            sets = make_sets(Sc, yc, St, ALPHA); hit = sets[np.arange(len(yt)), yt]; sz = sets.sum(1)
            rows.append(dict(dataset=dname, seed=seed, model=name, tuning=tuning, method=method, accuracy=acc, n_classes=K, n_test=len(yt),
                             **metrics(sets, yt, K, conflict), cov_lc20=hit[lc].mean(), cov_hard_knn=hit[hard].mean(), size_hard_knn=sz[hard].mean(),
                             cov_easy_knn=hit[~hard].mean(), wsc=wsc(Zt, hit, dirs), ssc=ssc(sz, hit), fit_s=fit_s, params=bp))
    return rows

if __name__ == "__main__":
    args = sys.argv[1:]; n = int(args[0]); extra = "--extra" in args; tuning = "both"
    if "--tuning" in args: tuning = args[args.index("--tuning") + 1]
    wanted = [a for i, a in enumerate(args[1:], 1) if not a.startswith("--") and args[i - 1] != "--tuning"]
    allds = {k: v for k, v in get_datasets().items() if k != "breast_tissue"}; allds.update(get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    pairs = [(m, t) for m in BASE for t in ("default", "tuned") if t in ("default", "tuned") and tuning in ("both", t) and not (m == "XCS" and t == "tuned")]
    pairs = [(m, t) for m, t in pairs if not (t == "tuned" and m not in GRIDS)]
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT); done = set(zip(old.dataset, old.seed, old.model, old.tuning))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [(m, t) for m, t in pairs if (dname, seed, m, t) not in done]
            if not todo: continue
            t = time.time(); rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
