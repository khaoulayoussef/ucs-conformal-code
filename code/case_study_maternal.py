"""CASE STUDY: triage of maternal health risk (UCI Maternal Health Risk) with UCS + conformal prediction.
Part 1  numbers over 30 random splits: UCS and RF, standard score vs APS (accuracy, coverage, coverage on hard cases, share of cases that need an expert).
Part 2  readable examples from split 0: vital signs, true risk, answer sets, and the rules that voted.
Usage: python case_study_maternal.py [REPEATS=30] [--data maternal|student]     (needs more_datasets2.py in the same folder; internet on first run)
       python case_study_maternal.py 3 --demo              (sandbox test on the wine data)
--data student = students' dropout / academic success (early-warning case). Writes case_study_numbers_<data>.csv and case_study_examples_<data>.txt."""
import sys, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from ucs_conformal_v2 import *
from rs_test_all import aps_from_P
ALPHA = 0.1; MAXTEST = 800
DATA = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "maternal"
DEMO = "--demo" in sys.argv; REPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 30
if DEMO:
    X, y, ntr, nca = get_datasets()["wine"]; FEAT = [f"feature{j}" for j in range(X.shape[1])]; CLS = [f"class {c}" for c in np.unique(y)]
else:
    from more_datasets2 import load_maternal, load_student, META
    X, y, ntr, nca = (load_student if DATA == "student" else load_maternal)(); FEAT, CLS = META["features"], META["classes"]
ITERS = 10000 if X.shape[1] >= 30 else 5000        # same rule as in reviewer_tests.py (many features -> more iterations)
def split(seed):
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    return Xtr, ytr, Xc, yc, Xt, yt, rng.rand(len(yc)), rng.rand(len(yt))
def hard_cases(Xtr, ytr, Xt, yt):       # same model-free definition as in reviewer_tests.py
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; idx = NearestNeighbors(n_neighbors=10).fit((Xtr - mu) / sd).kneighbors((Xt - mu) / sd, return_distance=False)
    dis = 1 - (ytr[idx] == yt[:, None]).mean(1); h = np.zeros(len(yt), bool); h[np.argsort(-dis, kind="stable")[:int(np.ceil(0.2 * len(yt)))]] = True; return h
def fit(name, seed, Xtr, ytr, Xs):
    random.seed(seed); np.random.seed(seed)
    if name == "UCS":
        m = ExSTraCS(learning_iterations=ITERS, N=500, nu=1, random_state=seed).fit(Xtr, ytr); return m, [votes(m, A) for A in Xs]
    m = RandomForestClassifier(200, random_state=seed).fit(Xtr, ytr); return m, [m.predict_proba(A) for A in Xs]
rows = []
for seed in range(REPS):
    Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut = split(seed); hard = hard_cases(Xtr, ytr, Xt, yt)
    for name in ("UCS", "RF"):
        m, (Vc, Vt) = fit(name, seed, Xtr, ytr, [Xc, Xt]); Pc, Pt = share(Vc), share(Vt); acc = (Pt.argmax(1) == yt).mean()
        for meth, (Sc, St) in {"standard": (1 - Pc, 1 - Pt), "APS": (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut))}.items():
            sets = make_sets(Sc, yc, St, ALPHA); hit = sets[np.arange(len(yt)), yt]; sz = sets.sum(1); single = sz == 1
            rows.append(dict(seed=seed, model=name, method=meth, accuracy=acc, coverage=hit.mean(), coverage_hard=hit[hard].mean(), mean_set_size=sz.mean(),
                             share_to_expert=(sz != 1).mean(), acc_when_single=(hit[single].mean() if single.any() else np.nan)))
    print("split", seed, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"case_study_numbers_{DATA}.csv", index=False)
pd.set_option("display.width", 200); T = R.groupby(["model", "method"]).mean(numeric_only=True).drop(columns="seed").round(3)
print("\nMeans over", REPS, "splits (target coverage 0.90; share_to_expert = cases whose answer is not a single class; acc_when_single = how often a single-class answer is right):\n", T.to_string())
# ---- Part 2: examples from split 0
Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut = split(0); m, (Vc, Vt) = fit("UCS", 0, Xtr, ytr, [Xc, Xt]); Pc, Pt = share(Vc), share(Vt)
S_std = make_sets(1 - Pc, yc, 1 - Pt, ALPHA); S_aps = make_sets(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), ALPHA); n = len(yt); ar = np.arange(n)
miss_std = ~S_std[ar, yt] & S_aps[ar, yt]; amb = (S_aps.sum(1) >= 2) & S_aps[ar, yt] & S_std[ar, yt]; sure = (S_aps.sum(1) == 1) & S_aps[ar, yt]
pick = list(np.where(miss_std)[0][:2]) + list(np.where(amb)[0][:2]) + list(np.where(sure)[0][:1])
def rule_text(cl):
    parts = []
    for a, c in zip(cl.specifiedAttList, cl.condition):
        lo, hi = (c if isinstance(c, (list, tuple, np.ndarray)) else (c, c)); parts.append(f"{lo:.1f} <= {FEAT[a]} <= {hi:.1f}")
    return " AND ".join(parts) if parts else "(always)"
out = []
for i in pick:
    why = "standard answer MISSES the true risk, APS answer contains it" if miss_std[i] else ("several risks possible -> refer to an expert" if amb[i] else "single clear answer")
    out.append(f"--- test case {i}: {why}"); out.append("  vital signs: " + ", ".join(f"{f}={v:.1f}" for f, v in zip(FEAT, Xt[i])))
    out.append(f"  true class: {CLS[yt[i]]} | standard answer: {[CLS[c] for c in np.where(S_std[i])[0]]} | APS answer: {[CLS[c] for c in np.where(S_aps[i])[0]]} | vote shares: " + ", ".join(f"{CLS[c]} {Pt[i,c]:.2f}" for c in range(len(CLS))))
    m.population.makeEvalMatchSet(m, Xt[i]); match = [m.population.popSet[r] for r in m.population.matchSet]; m.population.clearSets()
    for c in range(len(CLS)):
        top = sorted([cl for cl in match if cl.phenotype == sorted(m.env.formatData.phenotypeList)[c]], key=lambda cl: -cl.fitness * cl.numerosity)[:2]
        for cl in top: out.append(f"    rule for {CLS[c]}: IF {rule_text(cl)}  (weight {cl.fitness * cl.numerosity:.1f})")
open(f"case_study_examples_{DATA}.txt", "w", encoding="utf-8").write("\n".join(out)); print("\n".join(out))
