"""Holm and Benjamini-Hochberg correction for the recent tests (23 datasets, paired two-sided Wilcoxon on dataset means).
Usage: python holm_recent.py DATA_DIR      (needs the CSV files of the recent tests; prints a table and writes holm_recent.csv)
The family is fixed in advance: every comparison with a p value in the paper's text for these tests."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = sys.argv[1] if len(sys.argv) > 1 else "."
rd = lambda f: pd.read_csv(f"{D}/{f}.csv")
comb, tab, ds, nm, geo, fit, cmp_ = (rd(f) for f in ["combined_results", "tabpfn_results", "ds_results", "new_methods_results", "geom_results", "fitness_pilot_results", "compaction_results"])
def dm(df, metric, **flt):
    for k, v in flt.items(): df = df[df[k] == v]
    return df.groupby("dataset")[metric].mean()
rows = []
def test(name, a, b, metric):
    x, y = a.align(b, join="inner"); d = x - y
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    rows.append(dict(claim=name, metric=metric, diff=d.mean(), wins=int((d < 0).sum()), n=len(d), p=p))
U = lambda sc, rg="none": comb[(comb.model == "UCS") & (comb.score == sc) & (comb.regime == rg)]
for m in ["size", "cov_hard_knn", "share_single"]:
    test("rank score on smoothed shares vs ES-APS (UCS)", dm(U("es_saps_0.5"), m), dm(U("es_aps"), m), m) if m != "share_single" else test("rank score on smoothed shares vs ES-APS (UCS)", dm(U("es_saps_0.5"), m), dm(U("es_aps"), m), m)
    test("ES-APS vs APS (UCS)", dm(U("es_aps"), m), dm(U("aps"), m), m)
    test("deferral vs random deferral, ES-APS (UCS)", dm(U("es_aps", "defer"), m), dm(U("es_aps", "rand"), m), m)
T = lambda sc="aps", rg="none": tab[(tab.model == "TabPFN") & (tab.score == sc) & (tab.regime == rg)]
RF = comb[(comb.model == "RF") & (comb.score == "aps") & (comb.regime == "none")]
for m in ["size", "cov_hard_knn", "accuracy_kept"]:
    test("TabPFN vs RF", dm(T(), m), dm(RF, m), m)
for m in ["size", "cov_hard_knn"]:
    test("TabPFN vs UCS ES-APS", dm(T(), m), dm(U("es_aps"), m), m)
test("TabPFN deferral vs none", dm(T("aps", "defer"), "cov_hard_knn"), dm(T(), "cov_hard_knn"), "cov_hard_knn")
test("TabPFN deferral vs none", dm(T("aps", "defer"), "size"), dm(T(), "size"), "size")
Dn = lambda sc, rg="none": ds[(ds.score == sc) & (ds.regime == rg)]
for m in ["size", "cov_hard_knn"]:
    test("DS-APS vs ES-APS", dm(Dn("ds_aps"), m), dm(Dn("es_aps"), m), m)
test("DS-APS vs APS", dm(Dn("ds_aps"), "cov_hard_knn"), dm(Dn("aps"), "cov_hard_knn"), "cov_hard_knn")
for m in ["size", "cov_hard_knn"]:
    test("DS ignorance vs share deferral (ES-APS)", dm(Dn("es_aps", "ds_ignorance"), m), dm(Dn("es_aps", "share"), m), m)
test("DS ignorance vs random deferral (ES-APS)", dm(Dn("es_aps", "ds_ignorance"), "cov_hard_knn"), dm(Dn("es_aps", "rand"), "cov_hard_knn"), "cov_hard_knn")
N = lambda ex, me, mo="UCS": nm[(nm.model == mo) & (nm.exp == ex) & (nm.method == me)]
for m in ["size", "cov_hard_knn"]:
    test("alpha-allocation inter_cola vs s1_halfcal (UCS)", dm(N("alpha", "inter_cola"), m), dm(N("alpha", "s1_halfcal"), m), m)
    test("exact deferral vs current (UCS)", dm(N("defer_exact", "split_sel"), m), dm(N("defer_exact", "current"), m), m)
    test("isotonic iso_B vs raw_B (UCS)", dm(N("isocal", "iso_B"), m), dm(N("isocal", "raw_B"), m), m)
G = lambda v, rg: geo[(geo.version == v) & (geo.score == "es_aps") & (geo.regime == rg)]
for rg in ["none", "defer"]:
    test(f"geometry weighting g0 vs base ({rg})", dm(G("g0", rg), "cov_hard_knn"), dm(G("base", rg), "cov_hard_knn"), "cov_hard_knn")
F = lambda a, rg: fit[(fit.arm == a) & (fit.score == "es_aps") & (fit.regime == rg)]
for m in ["share_single", "acc_single", "size", "accuracy_kept", "cov_hard_knn"]:
    test("nu=5 vs nu=1 (ES-APS, no deferral)", dm(F("nu5", "none"), m), dm(F("nu1", "none"), m), m)
for m in ["accuracy_kept", "cov_hard_knn"]:
    test("nu=5 vs nu=1 (ES-APS, deferral)", dm(F("nu5", "defer"), m), dm(F("nu1", "defer"), m), m)
for m in ["size", "cov_hard_knn"]:
    test("nu=10 vs nu=1 (ES-APS, deferral)", dm(F("nu10", "defer"), m), dm(F("nu1", "defer"), m), m)
C = lambda me: cmp_[(cmp_.method == me) & (cmp_.score == "es_aps")]
for me in ["CRA2", "PDRC"]:
    for m in ["size", "cov_hard_knn", "accuracy"]:
        test(f"compaction {me} vs QRF (ES-APS, 5 repeats)", dm(C(me), m), dm(C("QRF"), m), m)
df = pd.DataFrame(rows).sort_values("p").reset_index(drop=True); m = len(df)
df["p_holm"] = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * df.p.values))
df["p_bh"] = np.minimum(1, np.minimum.accumulate((df.p.values * m / (np.arange(m) + 1))[::-1])[::-1])
df["Holm<0.05"] = df.p_holm < .05; df["BH<0.05"] = df.p_bh < .05
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 55)
print(f"{m} tests\n", df.round(4).to_string(index=False)); df.to_csv("holm_recent.csv", index=False)
