"""Full paper experiment: 2 rule systems (UCS, XCS) + 5 baselines, all with conformal sets at the same target.
Resumable: results are appended to paper_results.csv after every (dataset, seed, model); rerun the same command to continue.
Usage:  python paper_experiment.py SEEDS [dataset1 dataset2 ...]      e.g.  python paper_experiment.py 30
Needs scikit-ExSTraCS, scikit-XCS, scikit-learn, pandas, ucimlrepo; same folder as ucs_conformal_v2.py and rs_test_all.py."""
import sys, os, time, pickle, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from skXCS import XCS
from ucs_conformal_v2 import *          # get_datasets, votes, share, make_sets, metrics, CONFLICT, ExSTraCS, train_test_split
from rs_test_all import aps_from_P, raps, es_aps
from more_datasets import get_new_datasets
ALPHA = 0.1; OUT = "paper_results_v3.csv"; MAX_TEST_ = 400
ITERS = {"dermatology": 10000, "ctg_nsp": 5000, "digits": 5000, "segmentation": 5000, "yeast": 5000}      # UCS only; others 2000. XCS always 2000 (it broke at 10000 on dermatology)
XCS_P_GENERAL = {"dermatology": 0.9, "digits": 0.9}   # 34 features: default 0.5 leaves ~all test cases unmatched (accuracy = share of class 0)
MODELS = ["UCS", "XCS", "LR", "kNN", "SVM", "RF", "MLP"]
def make_baseline(name, seed):
    if name == "LR":  return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "kNN": return make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    if name == "SVM": return make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed))
    if name == "RF":  return RandomForestClassifier(100, random_state=seed)
    if name == "MLP": return make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=1000, random_state=seed))
def n_rules(m): return len(m.population.popSet)
def size_kb(m):
    try: return len(pickle.dumps(m)) / 1024
    except Exception: return np.nan
def run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname=""):
    if name == "XCS": iters = 2000
    """returns (Vc, Vt, T, info). V = vote-like matrix; P = share(V). T = typical total vote (rule models only)."""
    random.seed(seed); np.random.seed(seed); T = None
    t0 = time.time()
    if name == "UCS":
        m = ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr); fit_t = time.time() - t0
        t1 = time.time(); Vt = votes(m, Xt); pred_t = time.time() - t1; Vc = votes(m, Xc); T = np.median(votes(m, Xtr).sum(1))
        info = dict(n_rules=n_rules(m), size_kb=size_kb(m))
    elif name == "XCS":
        m = XCS(learning_iterations=iters, N=500, p_general=XCS_P_GENERAL.get(dname, 0.5), random_state=seed).fit(Xtr, ytr); fit_t = time.time() - t0
        t1 = time.time(); Vt = np.nan_to_num(m.predict_proba(Xt)); pred_t = time.time() - t1; Vc = np.nan_to_num(m.predict_proba(Xc))
        info = dict(n_rules=n_rules(m), size_kb=size_kb(m))
    else:
        m = make_baseline(name, seed).fit(Xtr, ytr); fit_t = time.time() - t0
        t1 = time.time(); Vt = m.predict_proba(Xt); pred_t = time.time() - t1; Vc = m.predict_proba(Xc)
        info = dict(n_rules=np.nan, size_kb=size_kb(m))
    info.update(fit_s=fit_t, pred_ms_per_case=1000 * pred_t / len(Xt))
    return Vc, Vt, T, info
def run_one(dname, seed, X, y, ntr, nca, models):
    K = len(np.unique(y)); rows = []; rng = np.random.RandomState(seed); iters = ITERS.get(dname, 2000)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAX_TEST_:
        keep = rng.choice(len(yt), MAX_TEST_, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))          # same randomisation for every model/method (paired)
    for name in models:
        Vc, Vt, T, info = run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname)
        Pc, Pt = share(Vc), share(Vt)
        if (Pt.argmax(1) == yt).mean() < 0.5: print(f"   WARNING {dname} seed {seed} {name}: accuracy {(Pt.argmax(1)==yt).mean():.2f} - training failed, drop this row", flush=True)
        conflict = Pt.max(1) < CONFLICT; acc = (Pt.argmax(1) == yt).mean()
        S = {"std": (1 - Pc, 1 - Pt), "aps": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut)),
             "raps": (raps(Pc, Uc, 0.02, 1), raps(Pt, Ut, 0.02, 1))}
        if name == "UCS":                # c = 0.1 was fixed BEFORE the 8 new datasets were added -> they are a genuine out-of-sample test
            for tag, c in (("es_aps", 0.1), ("es_aps_lo", 0.03), ("es_aps_hi", 0.3)): S[tag] = (es_aps(Vc, Uc, T, c), es_aps(Vt, Ut, T, c))
        for method, (Sc, St) in S.items():
            sets = make_sets(Sc, yc, St, ALPHA)
            lc = Pt.max(1) <= np.quantile(Pt.max(1), 0.2)              # the 20% least confident test cases of THIS model (fair across models)
            hit = sets[np.arange(len(yt)), yt]
            rows.append(dict(dataset=dname, seed=seed, model=name, method=method, accuracy=acc, share_conflict=conflict.mean(),
                             n_train=ntr, n_cal=nca, n_classes=K, n_test=len(yt), iters=(2000 if name == "XCS" else iters) if name in ("UCS", "XCS") else np.nan,
                             **metrics(sets, yt, K, conflict), cov_lc20=hit[lc].mean(), size_lc20=sets.sum(1)[lc].mean(), **info))
    return rows
if __name__ == "__main__":
    n = int(sys.argv[1]); wanted = sys.argv[2:]
    allds = {k: v for k, v in get_datasets().items() if k != "breast_tissue"}; allds.update(get_new_datasets(include_digits="digits" in wanted))
    ds = {k: v for k, v in allds.items() if (not wanted or k in wanted)}
    done = set(); 
    if os.path.exists(OUT):
        old = pd.read_csv(OUT); done = set(zip(old.dataset, old.seed, old.model))
    for dname, (X, y, ntr, nca) in ds.items():
        for seed in range(n):
            todo = [m for m in MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time(); rows = run_one(dname, seed, X, y, ntr, nca, todo)
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
