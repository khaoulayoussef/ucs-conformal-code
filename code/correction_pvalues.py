"""Multiple-test correction for the Wilcoxon p-values reported in the paper (Holm = family-wise error, Benjamini-Hochberg = false discovery rate).
Usage: python correction_pvalues.py      (no data needed: the p-values are those printed in the paper; 13/13 or 12/12 'p<0.001' are entered as the smallest possible value)"""
import numpy as np, pandas as pd
P = [  # (claim, p)
 ("APS > standard on hard cases: UCS", .0024), ("APS > standard on hard cases: XCS", .0020), ("APS > standard on hard cases: LR", .0005), ("APS > standard on hard cases: SVM", .0005), ("APS > standard on hard cases: RF", .0005), ("APS > standard on hard cases: MLP", .0005), ("APS > standard on hard cases: kNN", .0122),
 ("UCS hard-case coverage above baselines (standard score)", .0010), ("XCS hard-case coverage above baselines", .0137),
 ("RAPS shorter than APS (UCS)", .0010), ("ES-APS shorter than APS, not matched (UCS)", .0024), ("ES-APS shorter at equal coverage (UCS)", .0050),
 ("ES-APS on the six later datasets", .031),
 ("conflict-case coverage APS > standard: UCS", .003), ("conflict-case coverage APS > standard: XCS", .002),
 ("pooling vs one UCS", .0005), ("pooling vs 2500 rules", .0010), ("pooling vs 5x iterations", .042),
 ("model-free hard cases: UCS", .010), ("model-free hard cases: XCS", .001), ("model-free hard cases: LR", .00024), ("model-free hard cases: SVM", .00024), ("model-free hard cases: RF", .00024), ("model-free hard cases: MLP", .00024), ("model-free hard cases: GB", .00024),
 ("tuned UCS", .010), ("new datasets UCS", .016), ("new datasets XCS", .023), ("new datasets LR/SVM/MLP/RF/GB", .008), ("XCS without failed cells", .031),
 ("Mondrian groups: UCS size-stratified", .008), ("Mondrian groups: UCS worst-slice", .013), ("Mondrian groups: XCS size-stratified", .010),
 ("SAPS shorter than APS, UCS, no deferral (30 rep.)", .0327), ("SAPS shorter than APS, UCS, deferral 40% (30 rep.)", .0266),
 ("SAPS longer than APS, GB, no deferral (30 rep.)", .0002), ("SAPS longer than APS, GB, deferral 40% (30 rep.)", .0017),
]
df = pd.DataFrame(P, columns=["claim", "p"]).sort_values("p").reset_index(drop=True); m = len(df)
holm = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * df.p.values)); df["p_holm"] = holm
bh = np.minimum.accumulate((df.p.values * m / (np.arange(m) + 1))[::-1])[::-1]; df["p_bh"] = np.minimum(1, bh)
df["Holm<0.05"] = df.p_holm < .05; df["BH<0.05"] = df.p_bh < .05
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60); print(f"{m} tests\n", df.round(4).to_string(index=False))
