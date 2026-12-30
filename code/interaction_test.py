"""Interaction-heavy datasets (PMLB): the regime where rule systems might win. Pilot / full test, same pipeline as real_rules_test.py.
Usage: python interaction_test.py SEEDS [--tabpfn] [--demo] [dataset ...]        (resumable; writes interaction_results.csv)
Datasets (PMLB, downloaded from GitHub on first use and cached in data_cache/): GAMETES epistasis and heterogeneity sets, parity5+5, xd6, mofn_3_7_10, nursery, splice, led7, tic_tac_toe.
Models: UCS_nu1, UCS_nu10, XCS, RF, RF_tuned, GB, optional TabPFN v2.  Scores: APS (ES-APS also for UCS). Class-wise thresholds, alpha=0.1, same random numbers for all models."""
import sys, os, time, random, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sens_test import votes, hard_mask
from ucs_conformal_v2 import share
from skExSTraCS import ExSTraCS
from rs_test_all import aps_from_P, es_aps
from defer_saps_test import class_sets
from combined_test import metrics
try: from skXCS import XCS
except Exception: XCS = None
OUT = "interaction_results.csv"; TABPFN = "--tabpfn" in sys.argv; DEMO = "--demo" in sys.argv; MAXTEST = 1000
# key: (PMLB name, cases, attributes, train size, calibration size, UCS/XCS iterations)
DS = {"gam2_01": ("GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1", 1600, 20, 800, 400, 30000),
      "gam2_04": ("GAMETES_Epistasis_2_Way_20atts_0.4H_EDM_1_1", 1600, 20, 800, 400, 30000),
      "gam3_02": ("GAMETES_Epistasis_3_Way_20atts_0.2H_EDM_1_1", 1600, 20, 800, 400, 30000),
      "gamhet50": ("GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM_2_001", 1600, 20, 800, 400, 30000),
      "gamhet75": ("GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM_2_001", 1600, 20, 800, 400, 30000),
      "parity5p5": ("parity5+5", 1124, 10, 560, 280, 20000), "xd6": ("xd6", 973, 9, 480, 240, 10000),
      "mofn": ("mofn_3_7_10", 1324, 10, 650, 330, 10000), "nursery": ("nursery", 12958, 8, 1000, 500, 20000),
      "splice": ("splice", 3188, 60, 800, 400, 20000), "led7": ("led7", 3200, 7, 800, 400, 10000), "tictactoe": ("tic_tac_toe", 958, 9, 450, 250, 10000)}

def load(key):
    nm, n, p, ntr, nca, it = DS[key]; os.makedirs("data_cache", exist_ok=True); f = f"data_cache/pmlb_{key}.csv"
    if not os.path.exists(f):
        # PMLB stores its files with git-LFS: the raw.githubusercontent address returns an empty pointer, the media address returns the data
        D = pd.read_csv(f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{nm}/{nm}.tsv.gz".replace("+", "%2B"), sep="\t", compression="gzip"); D.to_csv(f, index=False)
    df = pd.read_csv(f); y = pd.factorize(df.pop("target").values)[0]
    X = df.apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()); X = X.loc[:, X.nunique() > 1].to_numpy(float)
    if abs(len(X) - n) > 0.02 * n or abs(X.shape[1] - p) > 2: print(f"!! {key}: shape {X.shape}, expected about {(n, p)} - check the dataset", flush=True)
    return X, y

def tabpfn_model(seed):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    try:
        import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception: dev = "cpu"
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=dev, random_state=seed)

def run(key, seed):
    nm, n, p, ntr, nca, iters = DS[key]; X, y = load(key); K = len(np.unique(y)); rng = np.random.RandomState(seed)
    if DEMO: iters = 1000
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xr, yr, train_size=nca, stratify=yr, random_state=seed)
    if len(yt) > MAXTEST: keep = rng.choice(len(yt), MAXTEST, replace=False); Xt, yt = Xt[keep], yt[keep]
    Uc, Ut = rng.rand(len(yc)), rng.rand(len(yt)); hard = hard_mask(Xtr, ytr, Xt, yt, 10, seed)
    cands = {}; info = {}
    for tag, nu in (("UCS_nu1", 1), ("UCS_nu10", 10)):
        random.seed(seed); np.random.seed(seed)
        m = ExSTraCS(learning_iterations=iters, N=1000, nu=nu, random_state=seed).fit(Xtr, ytr)
        Vc, Vt = votes(m, Xc), votes(m, Xt); T = np.median(votes(m, Xtr).sum(1)); Pc, Pt = share(Vc), share(Vt)
        cands[tag + "_aps"] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt); cands[tag + "_es_aps"] = (es_aps(Vc, Uc, T, 0.1), es_aps(Vt, Ut, T, 0.1), Pt)
        info[tag] = len(m.population.popSet)
    if XCS is not None:
        random.seed(seed); np.random.seed(seed)
        m = XCS(learning_iterations=iters, N=1000, p_general=0.9 if p >= 30 else 0.5, random_state=seed).fit(Xtr, ytr)
        Vc, Vt = np.nan_to_num(m.predict_proba(Xc)), np.nan_to_num(m.predict_proba(Xt)); Pc, Pt = share(Vc), share(Vt)
        cands["XCS_aps"] = (aps_from_P(Pc, Uc), aps_from_P(Pt, Ut), Pt)
    mods = [("RF", RandomForestClassifier(300, random_state=seed)), ("GB", GradientBoostingClassifier(random_state=seed))]
    grid = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 10], "max_depth": [None, 8]}
    mods.append(("RF_tuned", GridSearchCV(RandomForestClassifier(300, random_state=seed), grid, cv=3, n_jobs=1)))
    gb_grid = {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [1, 2, 3, 5]}
    mods.append(("GB_tuned", GridSearchCV(GradientBoostingClassifier(random_state=seed), gb_grid, cv=3, n_jobs=1)))
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mlp_grid = {"mlpclassifier__hidden_layer_sizes": [(32,), (64, 64), (128, 128)], "mlpclassifier__alpha": [1e-4, 1e-2], "mlpclassifier__learning_rate_init": [1e-3, 3e-3]}
    mods.append(("MLP_tuned", GridSearchCV(make_pipeline(StandardScaler(), MLPClassifier(max_iter=800, random_state=seed)), mlp_grid, cv=3, n_jobs=1)))
    if TABPFN: mods.append(("TabPFN", tabpfn_model(seed)))
    for name, mod in mods:
        mod.fit(Xtr, ytr); pc, pt = mod.predict_proba(Xc), mod.predict_proba(Xt); cands[name + "_aps"] = (aps_from_P(pc, Uc), aps_from_P(pt, Ut), pt)
    mc, mt = np.ones(len(yc), bool), np.ones(len(yt), bool); rows = []
    for nm_, (Sc, St, P) in cands.items():
        sets = class_sets(Sc, yc, St, mc, mt); r = metrics(sets, yt, P, hard); hm = np.zeros(len(yt), bool)
        hm[np.argsort(P.max(1), kind="stable")[: int(np.ceil(0.2 * len(yt)))]] = True
        r.update(cov_hard_model=sets[np.arange(len(yt)), yt][hm].mean(), model=nm_, dataset=key, seed=seed, n_classes=K,
                 n_rules=info.get(nm_.split("_aps")[0].split("_es")[0], np.nan))
        rows.append(r)
    return rows

def analyze():
    """python interaction_test.py analyze  : headline = UCS_nu10_aps against the BEST tuned standard model of each dataset (chosen on the mean test set size, a choice that favours the baselines).
    Wilcoxon over the datasets (mean of the repeats), then per dataset a paired Wilcoxon over the repeats, Holm correction over datasets."""
    from scipy.stats import wilcoxon
    o = pd.read_csv("interaction_results.csv"); BASE = [m for m in o.model.unique() if m.split("_aps")[0] in ("RF_tuned", "GB_tuned", "MLP_tuned", "TabPFN")]
    print("baselines used:", BASE); rows = []
    for d, g in o.groupby("dataset"):
        best = min(BASE, key=lambda m: g[g.model == m]["size"].mean())
        a = g[g.model == "UCS_nu10_aps"].sort_values("seed"); b = g[g.model == best].sort_values("seed")
        diff = a["size"].values - b["size"].values
        try: p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        except Exception: p = np.nan
        rows.append(dict(dataset=d, best_baseline=best.replace("_aps", ""), ucs_size=a["size"].mean(), base_size=b["size"].mean(), diff=diff.mean(), ucs_acc=a.accuracy_kept.mean(), base_acc=b.accuracy_kept.mean(),
                         ucs_cov=a.coverage.mean(), base_cov=b.coverage.mean(), ucs_cov_hard=a.cov_hard_model.mean(), base_cov_hard=b.cov_hard_model.mean(), n_seeds=len(a), p_paired=p))
    R = pd.DataFrame(rows); ok = R.p_paired.notna(); order = R[ok].p_paired.argsort().values; m = ok.sum(); holm = np.full(len(R), np.nan); pv = R[ok].p_paired.values
    adj = np.empty(m); run_max = 0
    for rank, i in enumerate(order): run_max = max(run_max, (m - rank) * pv[i]); adj[i] = min(1.0, run_max)
    holm[ok.values] = adj; R["p_holm"] = holm
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
    print("UCS shorter on", int((R["diff"] < 0).sum()), "of", len(R), "datasets; mean difference", round(R["diff"].mean(), 3))
    if len(R) >= 6: print("Wilcoxon over datasets: p =", round(wilcoxon(R["diff"]).pvalue, 4))
    R.round(4).to_csv("interaction_summary.csv", index=False)

if __name__ == "__main__":
    if sys.argv[1] == "analyze": analyze(); sys.exit()
    n = int(sys.argv[1]); wanted = [a for a in sys.argv[2:] if not a.startswith("--")]; done = set()
    if DEMO: OUT = "interaction_demo.csv"
    if os.path.exists(OUT): o = pd.read_csv(OUT); done = set(zip(o.dataset, o.seed))
    for key in (wanted or list(DS)):
        for seed in range(n):
            if (key, seed) in done: continue
            t = time.time()
            try: rows = run(key, seed)
            except Exception as e: print(f"!! {key} seed {seed}: {str(e)[:200]}", flush=True); break
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{key} seed {seed} done in {time.time() - t:.0f}s", flush=True)
    if os.path.exists(OUT):
        o = pd.read_csv(OUT)
        print(o.groupby(["dataset", "model"])[["accuracy_kept", "coverage", "size", "share_single", "cov_hard_model"]].mean().round(3).to_string())
