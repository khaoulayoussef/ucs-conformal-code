"""Extra public datasets for the Q2 version. Each download is checked against the expected shape; a wrong or failed
download is skipped with a message (never silently used). Classes with fewer than MIN_CLASS cases are removed (stratified splits need them).
Needs: pip install ucimlrepo   (internet on first run; files are cached in ./data_cache)"""
import os, numpy as np, pandas as pd
from sklearn.datasets import load_digits
MIN_CLASS = 10
# name: (UCI id, expected rows, expected features, n_train, n_calibration)
UCI_SETS = {
    "glass":        (42, 214, 9, 100, 50),
    "ecoli":        (39, 336, 7, 150, 70),
    "vehicle":      (149, 846, 18, 300, 150),
    "balance":      (12, 625, 4, 250, 100),
    "yeast":        (110, 1484, 8, 500, 250),
}
# OpenML versions (UCI's Seeds is not importable and UCI's Segmentation id returns only 210 rows)
OPENML_SETS = {"seeds": (1499, 210, 7, 90, 50), "segmentation": (36, 2310, 19, 400, 200)}
def load_openml(name):
    id_, n, p, ntr, nca = OPENML_SETS[name]
    os.makedirs("data_cache", exist_ok=True); f = f"data_cache/openml_{id_}.csv"
    if not os.path.exists(f):
        from sklearn.datasets import fetch_openml
        import traceback; D = None
        for parser, frame in (("liac-arff", True), ("liac-arff", False), ("pandas", True)):     # readers differ between scikit-learn/pandas versions
            try: D = fetch_openml(data_id=id_, as_frame=frame, parser=parser); break
            except Exception: err = traceback.format_exc()
        if D is None: print(err, flush=True); raise RuntimeError("all readers failed")
        if not isinstance(D.data, pd.DataFrame): D.data = pd.DataFrame(np.asarray(D.data))
        df = D.data.apply(pd.to_numeric, errors="coerce"); df["__y__"] = [str(v) for v in np.asarray(D.target)]; df.to_csv(f, index=False)
    df = pd.read_csv(f); y = df.pop("__y__").values
    X = df.apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()); X = X.loc[:, X.nunique() > 1].to_numpy(float)   # drop constant columns
    assert len(X) == n and abs(X.shape[1] - p) <= 1, f"{name}: got shape {X.shape}, expected about {(n, p)} - wrong dataset?"
    return _finish(X, y, ntr, nca)
def _finish(X, y, ntr, nca):
    y = pd.Series(y).astype(str).values
    vals, cnt = np.unique(y, return_counts=True); keep = np.isin(y, vals[cnt >= MIN_CLASS])
    X, y = X[keep], y[keep]
    return X.astype(float), pd.factorize(y)[0], ntr, nca
def load_uci(name):
    id_, n, p, ntr, nca = UCI_SETS[name]
    os.makedirs("data_cache", exist_ok=True); f = f"data_cache/uci_{id_}.csv"
    if not os.path.exists(f):
        from ucimlrepo import fetch_ucirepo
        D = fetch_ucirepo(id=id_)
        X = D.data.features.apply(pd.to_numeric, errors="coerce"); t = D.data.targets
        df = X.copy(); df["__y__"] = t.iloc[:, 0].values; df.to_csv(f, index=False)
    df = pd.read_csv(f); y = df.pop("__y__").values
    X = df.apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()).to_numpy(float)
    assert X.shape == (n, p), f"{name}: got shape {X.shape}, expected {(n, p)} - wrong dataset?"
    return _finish(X, y, ntr, nca)
def get_new_datasets(include_digits=False):   # digits (64 pixels) is excluded by default: UCS reaches only ~0.63 accuracy there
    d = {}
    if include_digits: X, y = load_digits(return_X_y=True); d["digits"] = _finish(X, y, 600, 300)
    for name in list(UCI_SETS) + list(OPENML_SETS):
        try: d[name] = load_uci(name) if name in UCI_SETS else load_openml(name)
        except Exception as e: print(f"!! could not load {name}: {str(e)[:120]} -> skipped", flush=True)
    return d
if __name__ == "__main__":      # python more_datasets.py  -> prints a check table
    for k, (X, y, ntr, nca) in get_new_datasets().items():
        print(f"{k:13s} cases {len(y):5d} features {X.shape[1]:3d} classes {len(np.unique(y))} smallest class {np.bincount(y).min()} train {ntr} cal {nca} test {len(y)-ntr-nca}")
