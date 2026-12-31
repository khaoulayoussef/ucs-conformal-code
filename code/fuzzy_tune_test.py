"""Targeted, TUNED test of Fuzzy-UCS (Dempster-Shafer inference) against a UCS tuned in the same way.
Put this file next to fuzzy_lcs_test.py (it imports it) in the folder of the paper.

Usage: python fuzzy_tune_test.py prepare SEEDS [--extra] [--all] [dataset ...]   (no name: the 4 preselected datasets; --all: every dataset)  writes tune_data/, tune_jobs.csv, tune_grid.csv
       (then the Julia command of the pack, once)
       python fuzzy_tune_test.py analyze SEEDS [--extra] [--all] [dataset ...]   fits UCS for every configuration, reads the Julia votes, writes tune_raw.csv (resumable) and prints the report
       python fuzzy_tune_test.py report                                  prints the report again from tune_raw.csv
       python fuzzy_tune_test.py --selftest                              (no data, no Julia needed)

Question: Fuzzy-UCS with Dempster-Shafer inference gave shorter sets than UCS on a few datasets with its default parameters (segmentation, ctg_nsp, vehicle, glass).
Does that survive when BOTH systems are tuned the same way?

Protocol (no peeking at the test data):
 - fresh seeds 100, 101, ... (new train / calibration / test splits, not the seeds 0-9 of the earlier runs);
 - the same 8 configurations for both systems: configuration 0 = the default of each system, configurations 1-7 = the same 7 parameter sets drawn once (seed 2027)
   from N, nu, theta_GA, chi, mu, tau (tournament size, theta_sel in UCS) and a learning budget x1 or x2;
 - for each (dataset, seed, system) the configuration is CHOSEN WITH THE CALIBRATION CASES ONLY: smallest APS set size obtained by cross-fitting on the calibration set
   (calibrate on one half, measure the sets on the other half, 20 random halvings, marginal threshold), ties broken by calibration accuracy;
 - the test cases are used only to report the chosen configuration (class-wise thresholds, alpha = 0.1, like the rest of the paper).
Folders and files (in the folder where you run it): tune_data/, tune_jobs.csv, tune_grid.csv, tune_votes/fz_ds/<run>.csv (written by Julia), tune_raw.csv."""
import sys, os, time, itertools, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import fuzzy_lcs_test as F
DATA, VOTES, JOBS, GRID_CSV, RAW = "tune_data", os.path.join("tune_votes", "fz_ds"), "tune_jobs.csv", "tune_grid.csv", "tune_raw.csv"
SEED0 = 100
def _maxtest():
    import reviewer_tests as R; return R.MAXTEST
DEFAULT_DATASETS = ["segmentation", "ctg_nsp", "vehicle", "glass"]
SPACE = dict(N=[500, 1000, 2000], nu=[1.0, 10.0], theta_GA=[25, 50, 100], chi=[0.6, 0.8, 0.95], mu=[0.02, 0.04, 0.08], tau=[0.4, 0.6, 0.8], mult=[1, 2])
FUZZY_DEFAULT = dict(N=500, nu=1.0, theta_GA=50, chi=0.8, mu=0.04, tau=0.4, mult=1)       # defaults of the Julia code (as in the earlier runs)

def make_grid(k=7, seed=2027):
    keys = list(SPACE); allc = list(itertools.product(*[SPACE[x] for x in keys])); random.Random(seed).shuffle(allc)
    return [dict(cfg=0, **FUZZY_DEFAULT)] + [dict(cfg=i + 1, **dict(zip(keys, c))) for i, c in enumerate(allc[:k])]

# ---------- selection with the calibration cases only ----------
def cal_criterion(Vc, yc, Uc, reps=20, seed=0):
    """cross-fitted APS set size on the calibration set (marginal threshold, alpha 0.1) and calibration accuracy; uses no test case"""
    P = F.share(Vc); S = F.aps_scores(P, Uc); n = len(yc); rng = np.random.RandomState(seed); sizes = []
    for _ in range(reps):
        idx = rng.permutation(n); a, b = idx[: n // 2], idx[n // 2:]
        for fit, ev in ((a, b), (b, a)):
            q = F.qhat(S[fit, :][np.arange(len(fit)), yc[fit]], F.ALPHA)
            sizes.append((S[ev] <= q).sum(1).mean())
    return float(np.mean(sizes)), float((P.argmax(1) == yc).mean())

def choose(df):
    """df: rows of one (dataset, seed, model) with columns cfg, crit_size, crit_acc -> the chosen cfg"""
    d = df.drop_duplicates("cfg").sort_values(["crit_size", "crit_acc", "cfg"], ascending=[True, False, True])
    return int(d.iloc[0].cfg)

# ---------- prepare ----------
def prepare(n, ds):
    grid = make_grid(); pd.DataFrame(grid).to_csv(GRID_CSV, index=False); jobs = []
    for dname, (X, y, ntr, nca) in ds.items():
        base = F.iters_of(dname, X.shape[1])
        for seed in range(SEED0, SEED0 + n):
            j = F.prepare_one(dname, seed, X, y, ntr, nca, base, _maxtest(), folder=DATA)
            for g in grid:
                jobs.append(dict(name=f"{j['name']}__c{g['cfg']}", train=j["train"], cal=j["cal"], test=j["test"], iters=int(base * g["mult"]), P_hash=j["P_hash"], seed=seed,
                                 N=g["N"], nu=g["nu"], theta_GA=g["theta_GA"], chi=g["chi"], mu=g["mu"], tau=g["tau"]))
    pd.DataFrame(jobs).to_csv(JOBS, index=False)
    print(pd.DataFrame(grid).to_string(index=False)); print(f"\n{len(jobs)} Julia runs written in {JOBS} ({len(ds)} datasets x {n} seeds x {len(grid)} configurations), splits in {DATA}/")

# ---------- analyze ----------
def ucs_fit(P3, g, seed, iters, Xtr, ytr):
    import random as rd; rd.seed(seed); np.random.seed(seed)
    if g["cfg"] == 0: return P3.ExSTraCS(learning_iterations=iters, N=500, nu=1, random_state=seed).fit(Xtr, ytr)      # the UCS of the paper
    return P3.ExSTraCS(learning_iterations=int(iters * g["mult"]), N=int(g["N"]), nu=g["nu"], chi=g["chi"], mu=g["mu"], theta_GA=int(g["theta_GA"]), theta_sel=g["tau"], random_state=seed).fit(Xtr, ytr)

def analyze(n, ds):
    import paper_experiment_v3 as P3
    grid = make_grid(); done = set()
    if os.path.exists(RAW): o = pd.read_csv(RAW); done = set(zip(o.dataset, o.seed))
    ran = missing = 0
    for dname, (X, y, ntr, nca) in ds.items():
        iters = F.iters_of(dname, X.shape[1])
        if X.shape[1] >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
        for seed in range(SEED0, SEED0 + n):
            if (dname, seed) in done: continue
            files = {g["cfg"]: os.path.join(VOTES, f"{dname}__s{seed}__c{g['cfg']}.csv") for g in grid}
            if not all(os.path.exists(f) for f in files.values()): missing += 1; continue
            t = time.time()
            try:
                Xtr, ytr, Xc, yc, Xt, yt, Uc, Ut = F.make_split(X, y, ntr, nca, seed, _maxtest()); rows = []
                for g in grid:
                    m = ucs_fit(P3, g, seed, iters, Xtr, ytr); Vc, Vt = P3.votes(m, Xc), P3.votes(m, Xt)
                    cs, ca = cal_criterion(Vc, yc, Uc); rows += [dict(model="UCS", cfg=g["cfg"], crit_size=cs, crit_acc=ca, **r) for r in F.evaluate(Vc, Vt, yc, yt, Uc, Ut)]
                    Vc, Vt = F.read_votes(files[g["cfg"]], yc, yt)
                    cs, ca = cal_criterion(Vc, yc, Uc); rows += [dict(model="FuzzyUCS_ds", cfg=g["cfg"], crit_size=cs, crit_acc=ca, **r) for r in F.evaluate(Vc, Vt, yc, yt, Uc, Ut)]
            except Exception as e: print(f"!! {dname} seed {seed} failed: {str(e)[:200]}", flush=True); continue
            pd.DataFrame([dict(dataset=dname, seed=seed, n_test=len(yt), **r) for r in rows]).to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False)
            print(f"{dname} seed {seed} done in {time.time() - t:.0f}s", flush=True); ran += 1
    if missing: print(f"{missing} (dataset, seed) pairs skipped: some votes files are missing in {VOTES}/ (run the Julia command first, it can be stopped and restarted)")
    if os.path.exists(RAW): report()

# ---------- report ----------
def boot_ci(x, reps=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.RandomState(seed)
    if len(x) < 3: return (np.nan, np.nan)
    m = [rng.choice(x, len(x)).mean() for _ in range(reps)]; return tuple(np.percentile(m, [2.5, 97.5]))

def report(raw=None):
    o = pd.read_csv(RAW) if raw is None else raw; o = o[o.score.isin(["aps", "lac"])]
    sel = []                          # chosen cfg per (dataset, seed, model), from calibration only
    for (d, s, m), g in o[o.score == "aps"].groupby(["dataset", "seed", "model"]): sel.append(dict(dataset=d, seed=s, model=m, cfg=choose(g)))
    sel = pd.DataFrame(sel)
    chosen = o.merge(sel, on=["dataset", "seed", "model", "cfg"]); chosen["variant"] = chosen.model + "_tuned"
    default = o[o.cfg == 0].copy(); default["variant"] = default.model + "_default"
    allv = pd.concat([chosen, default]); cols = ["accuracy", "coverage", "size", "share_empty", "cov_hard20"]
    print(f"\nTUNED TEST: {o.dataset.nunique()} datasets, {o.groupby('dataset').seed.nunique().to_dict()} seeds each, {o.cfg.nunique()} configurations per system (the chosen one is picked with the calibration cases only)")
    for sc in ("aps", "lac"):
        a = allv[allv.score == sc]
        print(f"\n--- {sc.upper()} (mean over seeds; test cases) ---")
        print(a.groupby(["dataset", "variant"])[cols].mean().round(3).to_string())
        print("all datasets together (mean of dataset means):"); print(a.groupby(["dataset", "variant"])[cols].mean().groupby("variant").mean().round(3).to_string())
    print("\n--- WHAT TUNING GAINED, APS set size (tuned - default; negative = tuning shortened the sets) ---")
    a = allv[allv.score == "aps"].pivot_table(index=["dataset", "seed"], columns="variant", values="size")
    for m in ("UCS", "FuzzyUCS_ds"):
        dd = (a[f"{m}_tuned"] - a[f"{m}_default"]); print(f"{m}: mean {dd.mean():+.3f}  by dataset: " + ", ".join(f"{k} {v:+.3f}" for k, v in dd.groupby(level=0).mean().items()))
    print("\n--- MAIN QUESTION: Fuzzy-UCS (ds) minus UCS, same tuning, APS set size and accuracy (per seed pairs; 95% bootstrap interval over seeds) ---")
    for kind in ("tuned", "default"):
        sz = a[f"FuzzyUCS_ds_{kind}"] - a[f"UCS_{kind}"]
        ac = allv[allv.score == "aps"].pivot_table(index=["dataset", "seed"], columns="variant", values="accuracy"); ac = ac[f"FuzzyUCS_ds_{kind}"] - ac[f"UCS_{kind}"]
        print(f"\n[{kind}]")
        for dname in sz.index.get_level_values(0).unique():
            x, y2 = sz.xs(dname).values, ac.xs(dname).values; lo, hi = boot_ci(x)
            print(f"  {dname:14s} size diff {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  shorter in {int((x < 0).sum())}/{len(x)} seeds   accuracy diff {y2.mean():+.3f}")
        pooled = sz.groupby(level=0).mean(); print(f"  mean over datasets: size diff {pooled.mean():+.3f}, accuracy diff {ac.groupby(level=0).mean().mean():+.3f}")
    if o.dataset.nunique() >= 8: across(allv)
    print("\n--- configuration chosen (number of (dataset, seed) pairs) ---")
    print(sel.groupby(["model", "cfg"]).size().unstack(0).fillna(0).astype(int).to_string())
    print("\nReading guide: tuned vs tuned is the fair comparison. A gain of Fuzzy-UCS that is present only in 'default' disappears with tuning of UCS. Few seeds = wide intervals: do not over-read.")


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def across(allv):
    """tests ACROSS datasets (Wilcoxon on dataset means), tuned vs tuned, Holm over the family; once for all datasets, once without the datasets that were preselected because Fuzzy-UCS looked good"""
    from scipy.stats import wilcoxon
    print("\n--- ACROSS DATASETS: Fuzzy-UCS (ds) tuned minus UCS tuned, Wilcoxon on dataset means, Holm over the 4 tests of each block ---")
    for label, keep in (("all datasets", None), (f"the datasets NOT preselected (without {', '.join(DEFAULT_DATASETS)})", set(DEFAULT_DATASETS))):
        d = allv[allv.variant.isin(["FuzzyUCS_ds_tuned", "UCS_tuned"])]
        if keep: d = d[~d.dataset.isin(keep)]
        m = d.groupby(["dataset", "score", "variant"])[["size", "accuracy", "coverage"]].mean().reset_index()
        tests = []
        for sc, col in (("aps", "size"), ("lac", "size"), ("aps", "accuracy"), ("aps", "coverage")):
            x = m[(m.score == sc)].pivot(index="dataset", columns="variant", values=col).dropna(); df_ = x["FuzzyUCS_ds_tuned"] - x["UCS_tuned"]
            try: pv = wilcoxon(df_).pvalue
            except ValueError: pv = np.nan
            lo, hi = boot_ci(df_.values); tests.append((f"{sc} {col}", len(df_), df_.mean(), lo, hi, int((df_ < 0).sum()), pv))
        ph = holm([t[-1] if not np.isnan(t[-1]) else 1.0 for t in tests]); print(f"\n[{label}]")
        for t, q in zip(tests, ph): print(f"  {t[0]:14s} n={t[1]:2d} datasets  mean diff {t[2]:+.3f} [{t[3]:+.3f}, {t[4]:+.3f}]  negative on {t[5]}/{t[1]}  p = {t[6]:.3f}  Holm p = {q:.3f}")

# ---------- selftest ----------
def selftest():
    rng = np.random.RandomState(0); n, K = 120, 3; yc = rng.randint(0, K, n); Uc = rng.rand(n)
    V = np.eye(K)[yc] * 5 + rng.rand(n, K) * 0.5; cs, ca = cal_criterion(V, yc, Uc); assert ca == 1.0 and cs < 1.3, (cs, ca)
    Vr = rng.rand(n, K); cs2, ca2 = cal_criterion(Vr, yc, Uc); assert cs2 > cs + 0.5 and ca2 < 0.6, (cs2, ca2)
    g = make_grid(); assert len(g) == 8 and g[0]["cfg"] == 0 and len({tuple(sorted(x.items())) for x in g}) == 8
    rows = []
    for d in list("abcdefghij"):
        for s in range(100, 105):
            for m, off in (("UCS", 0.0), ("FuzzyUCS_ds", -0.1)):
                for c in range(8):
                    for sc in ("aps", "lac"):
                        base = 2 + off + 0.05 * c + rng.rand() * 0.05; rows.append(dict(dataset=d, seed=s, n_test=100, model=m, cfg=c, crit_size=base + rng.rand() * 0.02, crit_acc=0.8, score=sc,
                                                                                      accuracy=0.8, share_no_vote=0, coverage=0.9, size=base, share_empty=0, cov_hard20=0.9))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): report(pd.DataFrame(rows))
    out = buf.getvalue(); assert "MAIN QUESTION" in out and "FuzzyUCS_ds_tuned" in out
    assert "ACROSS DATASETS" in out and "Holm p" in out
    sel = choose(pd.DataFrame(rows).query("dataset == 'a' and seed == 100 and model == 'UCS' and score == 'aps'")); assert sel == 0, sel
    print("selftest ok: calibration criterion, grid, selection and report all behave")

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--selftest" in args: selftest(); sys.exit()
    if not args or args[0] not in ("prepare", "analyze", "report"): print(__doc__); sys.exit()
    if args[0] == "report": report(); sys.exit()
    n = int(args[1]); extra = "--extra" in args; wanted = [a for a in args[2:] if not a.startswith("--")]; wanted = [] if "--all" in args else (wanted or DEFAULT_DATASETS)      # --all = every dataset
    ds = F.get_datasets(extra, wanted)
    if not ds: print("!! no dataset found: check the names you typed"); sys.exit()
    (prepare if args[0] == "prepare" else analyze)(n, ds)
