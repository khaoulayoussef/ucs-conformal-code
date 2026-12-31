"""Real test of class grouping on datasets with MANY rare classes (at least 4 classes with fewer than RARE = 30 calibration cases).
Usage: python rare_class_multi_test.py SEEDS [--extra] [dataset ...]     (resumable; writes rare_class_multi_results.csv)
       python rare_class_multi_test.py --list [--extra]                 (only lists, for each dataset, how many classes are rare in the calibration set; runs no model)
Why: rare_class_test.py could only use the six rule-based datasets, where "clustered" nearly always equals "pooled" (it needs at least 4 rare classes).
Here the datasets are those of score_test.py (same loader, same splits, same models UCS, RF, XCS, GB); a dataset is kept if, in the calibration set of seed 0,
at least 4 classes have fewer than 30 cases (you can force a name by typing it).  Thresholds, APS scores and the four methods (marginal, classwise, pooled,
clustered) are those of rare_class_test.py: this file only changes the data and the models.  Guarantee: pooled and clustered cover the GROUP of rare classes, not each
class: the question is whether the worst-class coverage and the rare-class coverage stay as high as with class-wise thresholds, at shorter sets."""
import sys, os, time, numpy as np, pandas as pd

OUT = "rare_class_multi_results.csv"; MODELS = ["UCS", "XCS", "RF", "GB"]

def split(X, y, ntr, nca, seed):
    import reviewer_tests as R
    from sklearn.model_selection import train_test_split
    rng = np.random.RandomState(seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)          # same calls as score_test.py
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > R.MAXTEST:
        keep = rng.choice(len(yt), R.MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    return Xtr, ytr, Xc, yc, Xt, yt, rng

def n_rare(y, ntr, nca):
    from sklearn.model_selection import train_test_split
    import rare_class_test as RC
    K = len(np.unique(y)); _, Xr, _, yr = train_test_split(np.zeros(len(y)), y, train_size=ntr, stratify=y, random_state=0)
    _, _, yc, _ = train_test_split(np.zeros(len(yr)), yr, train_size=nca, stratify=yr, random_state=0)
    cnt = np.bincount(yc, minlength=K); return K, int((cnt < RC.RARE).sum()), int(cnt.min())

def run_repeat(dname, seed, X, y, ntr, nca, models):
    import paper_experiment_v3 as P3, reviewer_tests as R
    from ucs_conformal_v2 import share
    from rs_test_all import aps_from_P
    import rare_class_test as RC
    K = len(np.unique(y)); p = X.shape[1]
    iters = P3.ITERS.get(dname, 10000 if p >= 30 else 2000)
    if p >= 30: P3.XCS_P_GENERAL.setdefault(dname, 0.9)
    Xtr, ytr, Xc, yc, Xt, yt, rng = split(X, y, ntr, nca, seed); Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); calcnt = np.bincount(yc, minlength=K); rows = []
    for name in models:
        Vc, Vt, _, _ = P3.run_model(name, seed, Xtr, ytr, Xc, Xt, iters, dname) if name in P3.MODELS else \
            (*R.fit_predict(name, R.DEFAULT[name], seed, Xtr, ytr, [Xc, Xt], iters, K)[0], None, None)
        Pc, Pt = share(Vc), share(Vt)
        res = RC.evaluate(aps_from_P(Pc, Uc), yc, aps_from_P(Pt, Ut), yt, K, seed)
        for tag, r in res.items():
            rows.append(dict(dataset=dname, seed=seed, model=name, threshold=tag, n_classes=K, min_cal_per_class=int(calcnt.min()),
                             n_rare_classes=int((calcnt < RC.RARE).sum()), **r))
    return rows

if __name__ == "__main__":
    import reviewer_tests as R
    args = sys.argv[1:]; extra = "--extra" in args; listing = "--list" in args
    nums = [a for a in args if a.isdigit()]; wanted = [a for a in args if not a.startswith("--") and not a.isdigit()]
    allds = {k: v for k, v in R.get_datasets().items() if k != "breast_tissue"}; allds.update(R.get_new_datasets())
    if extra:
        from more_datasets2 import get_extra_datasets; allds.update(get_extra_datasets())
    keep = {}
    for k, (X, y, ntr, nca) in allds.items():
        K, nr, mn = n_rare(y, ntr, nca)
        if listing: print(f"{k:22s} classes {K:3d}  rare classes {nr:3d}  smallest calibration count {mn}")
        if (wanted and k in wanted) or (not wanted and nr >= 4): keep[k] = (X, y, ntr, nca)
    if listing: print("kept:", ", ".join(keep) or "none"); sys.exit()
    n = int(nums[0]); done = set()
    if os.path.exists(OUT):
        o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed, o.model))
    print(f"{len(keep)} datasets with at least 4 rare classes: {', '.join(keep)}; {n} seeds; {len(done)} lines already in {OUT}", flush=True)
    if not keep: print("!! no dataset has 4 rare classes: type names to force some"); sys.exit()
    for dname, (X, y, ntr, nca) in keep.items():
        for seed in range(n):
            todo = [m for m in MODELS if (dname, seed, m) not in done]
            if not todo: continue
            t = time.time()
            try: rows = run_repeat(dname, seed, X, y, ntr, nca, todo)
            except Exception as e: print(f"!! {dname} seed {seed} failed: {str(e)[:150]}", flush=True); continue
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{dname} seed {seed} done in {time.time()-t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["model", "threshold"])[["coverage", "size", "cov_rare", "class_cov_min", "n_rare_classes"]].mean().round(3).to_string())
