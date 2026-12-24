"""8 extra OpenML datasets for the reviewer round (3 of them large: page-blocks, phoneme, pendigits).
Loaded BY NAME (more robust than ids). Each download is checked against the expected shape; a wrong or failed download is
skipped with a message, never silently used. Needs internet on first run; files are cached in ./data_cache.
Training and calibration sizes are fixed (600 / 300 for the large sets) so the cost per repeat stays small."""
import os, numpy as np, pandas as pd
from more_datasets import _finish
# name: (openml name, version, expected rows, expected features, n_train, n_calibration)
EXTRA = {
    "diabetes":     ("diabetes", 1, 768, 8, 300, 150),
    "banknote":     ("banknote-authentication", 1, 1372, 4, 500, 250),
    "blood":        ("blood-transfusion-service-center", 1, 748, 4, 300, 150),
    "cmc":          ("cmc", 1, 1473, 9, 500, 250),
    "ionosphere":   ("ionosphere", 1, 351, 34, 150, 80),
    "page_blocks":  ("page-blocks", 1, 5473, 10, 600, 300),
    "phoneme":      ("phoneme", 1, 5404, 5, 600, 300),
    "pendigits":    ("pendigits", 1, 10992, 16, 600, 300),
}
def _fetch(nm, ver):
    """tries three ways to read the OpenML file (versions of scikit-learn / pandas differ); prints the real error if all fail"""
    import traceback
    from sklearn.datasets import fetch_openml
    last = None
    for parser, frame in (("liac-arff", True), ("liac-arff", False), ("pandas", True)):
        try: return fetch_openml(name=nm, version=ver, as_frame=frame, parser=parser)
        except Exception as e: last = traceback.format_exc()
    print(last, flush=True); raise RuntimeError("all three readers failed (see the error above)")
def load_extra(key):
    nm, ver, n, p, ntr, nca = EXTRA[key]; os.makedirs("data_cache", exist_ok=True); f = f"data_cache/extra_{key}.csv"
    if not os.path.exists(f):
        D = _fetch(nm, ver)
        X = D.data.copy() if isinstance(D.data, pd.DataFrame) else pd.DataFrame(np.asarray(D.data))
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]): X[c] = pd.factorize(X[c].astype(object))[0]
        X["__y__"] = [str(v) for v in np.asarray(D.target)]; X.to_csv(f, index=False)
    df = pd.read_csv(f); y = df.pop("__y__").values
    X = df.apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median()); X = X.loc[:, X.nunique() > 1].to_numpy(float)
    assert abs(len(X) - n) <= 0.02 * n and abs(X.shape[1] - p) <= 1, f"{key}: got shape {X.shape}, expected about {(n, p)} - wrong dataset?"
    return _finish(X, y, ntr, nca)
META = {}      # feature and class names of the application datasets (filled by the loaders)
MATERNAL_META = META
def load_maternal():
    """UCI Maternal Health Risk (id 863): 6 vital-sign features, 3 risk levels. Duplicate rows are REMOVED first (a repeated row could fall in both training and test)."""
    os.makedirs("data_cache", exist_ok=True); f = "data_cache/extra_maternal.csv"
    if not os.path.exists(f):
        from ucimlrepo import fetch_ucirepo
        D = fetch_ucirepo(id=863); df = D.data.features.copy(); df["__y__"] = [str(v) for v in D.data.targets.iloc[:, 0].values]; df.to_csv(f, index=False)
    df = pd.read_csv(f); n_raw = len(df)
    assert 1000 <= n_raw <= 1020 and df.shape[1] == 7, f"maternal: got shape {df.shape}, expected about (1013, 7)"
    df = df.drop_duplicates().reset_index(drop=True); y = df.pop("__y__").astype(str).values
    print(f"maternal: {n_raw} rows, {len(df)} after removing duplicates; classes {dict(pd.Series(y).value_counts())}", flush=True)
    META.update(features=list(df.columns), classes=list(pd.factorize(y)[1]))
    return _finish(df.to_numpy(float), y, int(0.45 * len(df)), int(0.20 * len(df)))
def load_student():
    """UCI Predict Students' Dropout and Academic Success (id 697): enrolment + first/second-semester data, 3 classes (dropout / enrolled / graduate)."""
    os.makedirs("data_cache", exist_ok=True); f = "data_cache/extra_student.csv"
    if not os.path.exists(f):
        from ucimlrepo import fetch_ucirepo
        D = fetch_ucirepo(id=697); df = D.data.features.copy(); df["__y__"] = [str(v) for v in D.data.targets.iloc[:, 0].values]; df.to_csv(f, index=False)
    df = pd.read_csv(f); n_raw = len(df)
    assert 4300 <= n_raw <= 4500 and 33 <= df.shape[1] - 1 <= 38, f"student: got shape {df.shape}, expected about (4424, 37)"
    df = df.drop_duplicates().reset_index(drop=True); y = df.pop("__y__").astype(str).values
    df = df.loc[:, df.nunique() > 1]
    print(f"student: {n_raw} rows, {len(df)} after removing duplicates, {df.shape[1]} features; classes {dict(pd.Series(y).value_counts())}", flush=True)
    META.update(features=list(df.columns), classes=list(pd.factorize(y)[1]))
    return _finish(df.to_numpy(float), y, 600, 300)
def get_extra_datasets():
    d = {}
    try: d["student"] = load_student()
    except Exception as e: print(f"!! could not load student: {str(e)[:150]} -> skipped", flush=True)
    try: d["maternal"] = load_maternal()
    except Exception as e: print(f"!! could not load maternal: {str(e)[:150]} -> skipped", flush=True)
    for k in EXTRA:
        try: d[k] = load_extra(k)
        except Exception as e: print(f"!! could not load {k}: {str(e)[:150]} -> skipped", flush=True)
    return d
if __name__ == "__main__":
    for k, (X, y, ntr, nca) in get_extra_datasets().items():
        print(f"{k:12s} cases {len(y):5d} features {X.shape[1]:3d} classes {len(np.unique(y))} smallest class {np.bincount(y).min()} train {ntr} cal {nca} test {len(y)-ntr-nca}")
