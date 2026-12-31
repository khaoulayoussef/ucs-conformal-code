"""Fuzzy-UCS and beta4-UCS (Julia code of Shiraishi et al.) inside the conformal protocol of the paper.
Usage: python fuzzy_lcs_test.py prepare SEEDS [--extra] [dataset ...]     writes fuzzy_data/*.csv and fuzzy_jobs.csv (the splits that the Julia scripts read)
       python fuzzy_lcs_test.py analyze SEEDS [--extra] [--models UCS,XCS] [dataset ...]     reads fuzzy_votes/*, writes fuzzy_results.csv (resumable)
       add  --N 2000  to prepare and analyze for the robustness test: folders and files get the suffix _N2000, UCS is re-run with N = 2000 (UCS_N2000), only the two Fuzzy-UCS versions are used
       python fuzzy_lcs_test.py --selftest                                 (no data, no Julia needed)

Why: a reviewer can ask "why no fuzzy rule systems?".  Fuzzy-UCS (Orriols-Puig, Casillas, Bernado-Mansilla 2009) is a UCS whose rules have fuzzy conditions; beta4-UCS (Shiraishi et al. 2026)
lets each rule move between crisp and fuzzy.  The Julia scripts export their vote vectors; here the SAME conformal step as the rest of the paper is applied to them.

Protocol (identical to ert_test.py): same train / calibration / test split of every (dataset, seed), same test-case subsample, same random numbers U for the randomised APS,
class-wise thresholds, alpha = 0.1.  UCS is re-run on the same split, so every comparison is paired.
Same learning budget: the number of learning iterations of UCS (ITERS of paper_experiment_v3.py) is given to the Julia code, and the maximum number of rules is 500, as for UCS.
Scores: aps (randomised APS on the vote shares, the paper's reference) and lac (1 - share of the label).  Votes are turned into shares like for UCS: v / sum(v); a case with no vote gets 1/K for every class.
Folders (all in the folder where you run the script): fuzzy_data/ (splits), fuzzy_jobs.csv, fuzzy_votes/<variant>/<run>.csv (written by Julia), fuzzy_results.csv."""
import sys, os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ALPHA = 0.1
DATA, VOTES, JOBS, OUT = "fuzzy_data", "fuzzy_votes", "fuzzy_jobs.csv", "fuzzy_results.csv"
VARIANTS = {"FuzzyUCS_vote": "fz_vote", "FuzzyUCS_ds": "fz_ds", "Beta4UCS": "b4"}

# ---------- split, identical to ert_test.run_repeat ----------
def make_split(X, y, ntr, nca, seed, maxtest):
    from sklearn.model_selection import train_test_split
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > maxtest:
        keep = rng.choice(len(yt), maxtest, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt))
    return Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut

def write_csv(path, X, y):
    df = pd.DataFrame(np.asarray(X, float)); df["y"] = np.asarray(y, int)
    df.to_csv(path, header=False, index=False, na_rep="?", float_format="%.10g")

def prepare_one(dname, seed, X, y, ntr, nca, iters, maxtest, folder=DATA):
    K = len(np.unique(y)); assert (np.unique(y) == np.arange(K)).all(), f"{dname}: labels must be 0..K-1"
    Xtr, ytr, Xc, yc, Xt, yt, _, _ = make_split(X, y, ntr, nca, seed, maxtest)
    os.makedirs(folder, exist_ok=True); name = f"{dname}__s{seed}"; paths = {}
    for tag, (A, b) in dict(train=(Xtr, ytr), cal=(Xc, yc), test=(Xt, yt)).items():
        paths[tag] = os.path.abspath(os.path.join(folder, f"{name}__{tag}.csv")); write_csv(paths[tag], A, b)
    return dict(name=name, train=paths["train"], cal=paths["cal"], test=paths["test"], iters=int(iters), P_hash=0.8 if X.shape[1] >= 30 else 0.33, seed=int(seed))

# ---------- conformal part ----------
def share(V):
    V = np.asarray(V, float); s = V.sum(1, keepdims=True); K = V.shape[1]
    return np.where(s > 0, V / np.maximum(s, 1e-12), 1.0 / K)

def aps_scores(P, U):
    order = np.argsort(-P, axis=1, kind="stable"); Ps = np.take_along_axis(P, order, 1); cum = np.cumsum(Ps, 1) - Ps
    S = np.empty_like(P); np.put_along_axis(S, order, cum + U[:, None] * Ps, 1); return S

def lac_scores(P): return 1.0 - P

def qhat(s, a):
    n = len(s); return np.inf if n == 0 else np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n))

def classwise_sets(Sc, yc, St):
    K = Sc.shape[1]; s = Sc[np.arange(len(yc)), yc]; allq = qhat(s, ALPHA)
    q = np.array([qhat(s[yc == c], ALPHA) if (yc == c).sum() else allq for c in range(K)])
    return St <= q[None, :]

def evaluate(Vc, Vt, yc, yt, Uc, Ut):
    """one dict per score; V = vote matrices (calibration, test)"""
    Pc, Pt = share(Vc), share(Vt); n = len(yt); hard = np.zeros(n, bool)
    hard[np.argsort(Pt.max(1), kind="stable")[: int(np.ceil(0.2 * n))]] = True
    acc = float((Pt.argmax(1) == yt).mean()); zero = float((np.asarray(Vt).sum(1) <= 0).mean()); rows = []
    for score, (Sc, St) in dict(aps=(aps_scores(Pc, Uc), aps_scores(Pt, Ut)), lac=(lac_scores(Pc), lac_scores(Pt))).items():
        sets = classwise_sets(Sc, yc, St); hit = sets[np.arange(n), yt]; sz = sets.sum(1)
        rows.append(dict(score=score, accuracy=acc, share_no_vote=zero, coverage=hit.mean(), size=sz.mean(), share_empty=(sz == 0).mean(), cov_hard20=hit[hard].mean()))
    return rows

def read_votes(path, yc, yt):
    """votes file written by the Julia scripts; checks that labels and order are those of the Python split"""
    d = pd.read_csv(path); vc = [c for c in d.columns if c.startswith("v")]
    c, t = d[d.split == "cal"].sort_values("row"), d[d.split == "test"].sort_values("row")
    if len(c) != len(yc) or len(t) != len(yt) or not (c.label.values == yc).all() or not (t.label.values == yt).all():
        raise ValueError(f"{os.path.basename(path)}: labels or sizes differ from the Python split (not the same cases)")
    return c[vc].values, t[vc].values

def summarise(o, bases=("UCS",)):
    print(o.groupby(["model", "score"])[["accuracy", "share_no_vote", "coverage", "size", "share_empty", "cov_hard20"]].mean().round(3).to_string())
    from scipy.stats import wilcoxon
    d = o.groupby(["dataset", "model", "score"]).mean(numeric_only=True).reset_index()
    pairs = [(m, b) for b in bases for m in sorted(set(d.model) - set(bases))]
    if len(bases) > 1: pairs.append((bases[0], bases[1]))      # UCS with the larger N against UCS with N = 500
    for m, bname in pairs:
        base = d[d.model == bname]
        for sc in ("aps", "lac"):
            a = base[base.score == sc].set_index("dataset"); b = d[(d.model == m) & (d.score == sc)].set_index("dataset"); common = a.index.intersection(b.index)
            if len(common) < 5: continue
            for col in ("size", "accuracy"):
                x, y = b.loc[common, col].values, a.loc[common, col].values
                try: p = wilcoxon(x, y).pvalue
                except ValueError: p = np.nan
                print(f"{m} - {bname}, {sc}, {col}: mean difference {np.mean(x - y):+.3f}, smaller on {int((x < y).sum())} of {len(common)} datasets, Wilcoxon p = {p:.3f} (not corrected)")

# ---------- selftest ----------
def selftest():
    import tempfile, shutil
    rng = np.random.RandomState(0); n = 1500; K = 3
    X = rng.randn(n, 4); y = np.argmax(X[:, :K] + 0.8 * rng.randn(n, K), 1)
    tmp = tempfile.mkdtemp(); cwd = os.getcwd(); os.chdir(tmp)
    try:
        job = prepare_one("toy", 1, X, y, 500, 500, 2000, 400)
        tr = pd.read_csv(job["train"], header=None); assert tr.shape == (500, 5) and tr.iloc[:, -1].isin(range(K)).all(), "train file format"
        Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut = make_split(X, y, 500, 500, 1, 400)
        def fake(Xa, ya):     # votes like a rule system: noisy, some cases without any vote
            V = np.exp(2.0 * (Xa[:, :K] - Xa[:, :K].max(1, keepdims=True))) * rng.uniform(0.5, 1.5, (len(Xa), K)); V[rng.rand(len(Xa)) < 0.05] = 0; return V
        Vc, Vt = fake(Xc, yc), fake(Xt, yt)
        os.makedirs(os.path.join(VOTES, "fz_vote"))
        rows = ["split,row,label,n_exp," + ",".join(f"v{k}" for k in range(K))]
        for tag, V, lab in (("cal", Vc, yc), ("test", Vt, yt)):
            rows += [f"{tag},{i + 1},{lab[i]},3," + ",".join(f"{v:.12g}" for v in V[i]) for i in range(len(lab))]
        p = os.path.join(VOTES, "fz_vote", "toy__s1.csv"); open(p, "w").write("\n".join(rows) + "\n")
        Vc2, Vt2 = read_votes(p, yc, yt); assert np.allclose(Vc2, Vc) and np.allclose(Vt2, Vt), "round trip of the votes file"
        bad = False
        try: read_votes(p, yc[::-1].copy(), yt)
        except ValueError: bad = True
        assert bad, "a votes file for other cases must be refused"
        cov = []
        for s in range(40):    # coverage of the class-wise APS thresholds on fresh random splits
            r = np.random.RandomState(100 + s); Xa = r.randn(1200, 4); ya = np.argmax(Xa[:, :K] + 0.8 * r.randn(1200, K), 1)
            _, _, Xc_, yc_, Xt_, yt_, Uc_, Ut_ = make_split(Xa, ya, 300, 400, s, 400)
            cov.append(evaluate(fake(Xc_, yc_), fake(Xt_, yt_), yc_, yt_, Uc_, Ut_)[0]["coverage"])
        m = float(np.mean(cov)); print("mean coverage of aps over 40 toy splits:", round(m, 3)); assert 0.88 < m < 0.94, "coverage should be close to 0.9"
        e = evaluate(Vc, Vt, yc, yt, Uc, Ut); print({k: round(v, 3) if isinstance(v, float) else v for k, v in e[0].items()})
        assert e[0]["share_no_vote"] > 0, "cases without vote must be counted"
        print("selftest OK")
    finally:
        os.chdir(cwd); shutil.rmtree(tmp, ignore_errors=True)

# ---------- main ----------
def get_datasets(extra, wanted):
    import reviewer_tests as R
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    return {k: v for k, v in allds.items() if (not wanted or k in wanted)}

def iters_of(dname, p):
    import paper_experiment_v3 as P3
    return P3.ITERS.get(dname, 10000 if p >= 30 else 2000)

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--selftest" in args: selftest(); sys.exit()
    if len(args) < 2 or args[0] not in ("prepare", "analyze"): print(__doc__); sys.exit()
    mode, n = args[0], int(args[1]); extra = "--extra" in args
    N = int(args[args.index("--N") + 1]) if "--N" in args else 500       # maximum number of rules given to the Julia code and to the extra UCS run
    if N != 500:
        sfx = f"_N{N}"; DATA, VOTES = DATA + sfx, VOTES + sfx; JOBS, OUT = JOBS.replace(".csv", sfx + ".csv"), OUT.replace(".csv", sfx + ".csv")
        VARIANTS = {k: v for k, v in VARIANTS.items() if k != "Beta4UCS"}       # only the two Fuzzy-UCS versions are run with the larger N
    models = ["UCS"]
    if "--models" in args: models = args[args.index("--models") + 1].split(",")
    skip = {args[args.index("--models") + 1]} if "--models" in args else set()
    if "--N" in args: skip.add(args[args.index("--N") + 1])
    wanted = [a for a in args[2:] if not a.startswith("--") and a not in skip]
    import reviewer_tests as R, paper_experiment_v3 as P3
    ds = get_datasets(extra, wanted)
    if not ds: print("!! no dataset found: check the names you typed"); sys.exit()
    if mode == "prepare":
        jobs = []
        for dname, (X, y, ntr, nca) in ds.items():
            for seed in range(n): jobs.append(prepare_one(dname, seed, X, y, ntr, nca, iters_of(dname, X.shape[1]), R.MAXTEST, folder=DATA))
        pd.DataFrame(jobs).to_csv(JOBS, index=False); print(f"{len(jobs)} runs written in {JOBS}, splits in {DATA}/" + (f"  (use -N {N} and the folders {VOTES}/ in the Julia commands)" if N != 500 else ""))
    else:
        done = set()
        if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
        ran = missing = 0
        for dname, (X, y, ntr, nca) in ds.items():
            p = X.shape[1]; iters = iters_of(dname, p)
            if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
            for seed in range(n):
                if (dname, seed) in done: continue
                files = {v: os.path.join(VOTES, d, f"{dname}__s{seed}.csv") for v, d in VARIANTS.items()}
                if not all(os.path.exists(f) for f in files.values()): missing += 1; continue
                t = time.time()
                try:
                    Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut = make_split(X, y, ntr, nca, seed, R.MAXTEST); rows = []
                    for name in models:
                        Vc, Vt, _, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname)
                        rows += [dict(model=name, **r) for r in evaluate(Vc, Vt, yc, yt, Uc, Ut)]
                    if N != 500:      # UCS again with the larger maximum number of rules, same split, same seed
                        import random; random.seed(seed); np.random.seed(seed)
                        mN = P3.ExSTraCS(learning_iterations=iters, N=N, nu=1, random_state=seed).fit(Xtr, ytr)
                        rows += [dict(model=f"UCS_N{N}", **r) for r in evaluate(P3.votes(mN, Xc), P3.votes(mN, Xt), yc, yt, Uc, Ut)]
                    for v, f in files.items():
                        Vc, Vt = read_votes(f, yc, yt); rows += [dict(model=v, **r) for r in evaluate(Vc, Vt, yc, yt, Uc, Ut)]
                except Exception as e: print(f"!! {dname} seed {seed} failed: {str(e)[:200]}", flush=True); continue
                pd.DataFrame([dict(dataset=dname, seed=seed, n_classes=len(np.unique(y)), n_test=len(yt), **r) for r in rows]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                print(f"{dname} seed {seed} done in {time.time() - t:.0f}s", flush=True); ran += 1
        if missing: print(f"{missing} (dataset, seed) pairs skipped: a votes file is missing in {VOTES}/ (run the three Julia commands first)")
        if os.path.exists(OUT): o = pd.read_csv(OUT); print(f"{len(o)} lines in {OUT}"); summarise(o, bases=(f"UCS_N{N}", "UCS") if N != 500 else ("UCS",))
