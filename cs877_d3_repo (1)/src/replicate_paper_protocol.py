#!/usr/bin/env python3
"""replicate_paper_protocol.py -- re-runs the BINARY pipeline described by Gamal et al. (2024) and tests the
leakage hypothesis of the report (Section 5.2): SMOTE applied BEFORE the train/test split (their Fig. 4 order)
versus SMOTE applied to the training split only.

Paper setting (as far as the text allows): binary label (BENIGN=0, attack=1), SMOTE, Min-Max scaling, 80/20 split,
LSTM with 120 units per hidden layer, ReLU, dropout 0.2, Adam, MSE loss, sigmoid output, batch 500, 20 epochs.
NOT reproducible from the CSV files used in the notebook: the one-hot Source/Destination IP columns (the
'MachineLearningCVE' CSVs contain no IP addresses).  The input layout of the LSTM is not stated in the paper;
we feed the features as a sequence of length n_features (same as our baseline).

Variants (per seed):   paper_order  : SMOTE(all data) -> scale -> split 80/20 -> train -> test
                       train_only   : split 80/20 -> SMOTE(train) -> scale(fit on train) -> train -> test (leak-free)
Writes <out>/paper_protocol.csv (seed, variant, accuracy, precision, recall, f1, far).

  python src/replicate_paper_protocol.py --input-dir /kaggle/input --fraction 0.10 --seeds 42 43 44 --out results/raw
  python src/replicate_paper_protocol.py --input-dir /tmp/fake --smoke --out /tmp/smoke      # self-test
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

def load_binary(input_dir, fraction, seed):
    paths = [os.path.join(r, f) for r, _, fs in os.walk(input_dir) for f in fs if f.lower().endswith(".csv")]
    parts = []
    for p in sorted(paths):
        for ch in pd.read_csv(p, chunksize=200000, low_memory=False, encoding="utf-8-sig", encoding_errors="replace"):
            ch.columns = ch.columns.str.strip()
            if "Label" not in ch.columns: continue
            ch = ch.sample(frac=fraction, random_state=seed)
            y = (ch["Label"].astype(str).str.strip() != "BENIGN").astype("int8")
            X = ch.drop(columns=["Label"]).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            parts.append((X, y))
    X = pd.concat([p[0] for p in parts], ignore_index=True); y = pd.concat([p[1] for p in parts], ignore_index=True)
    ok = X.notna().all(axis=1)                       # the paper deletes rows with missing/inf values
    X, y = X[ok], y[ok]
    X = X.loc[:, X.nunique() > 1]                    # drop all-constant columns (paper does the same)
    return X.to_numpy("float32"), y.to_numpy()

def build(n_in, kind):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
    if kind == "lstm":
        return Sequential([Input(shape=(n_in, 1)), LSTM(120, return_sequences=True, activation="relu"), Dropout(.2),
                           LSTM(120, activation="relu"), Dropout(.2), Dense(1, activation="sigmoid")])
    return Sequential([Input(shape=(n_in,)), Dense(120, activation="relu"), Dropout(.2), Dense(120, activation="relu"), Dropout(.2), Dense(1, activation="sigmoid")])

def run(variant, X, y, seed, kind, epochs):
    import tensorflow as tf
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    sm = SMOTE(random_state=seed)
    if variant == "paper_order":
        Xr, yr = sm.fit_resample(X, y); Xr = MinMaxScaler().fit_transform(Xr).astype("float32")
        Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.20, random_state=seed)
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
        Xtr, ytr = sm.fit_resample(Xtr, ytr); sc = MinMaxScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr).astype("float32"), sc.transform(Xte).astype("float32")
    if kind == "lstm": Xtr, Xte = Xtr[..., None], Xte[..., None]
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    m = build(Xtr.shape[1], kind); m.compile(optimizer="adam", loss="mse", metrics=["accuracy"])
    t = time.perf_counter(); m.fit(Xtr, ytr, batch_size=500, epochs=epochs, verbose=0); secs = time.perf_counter() - t
    p = (m.predict(Xte, batch_size=2048, verbose=0).ravel() > 0.5).astype(int)
    far = float(np.mean(p[yte == 0] == 1))
    return dict(seed=seed, variant=variant, model=kind, n_test=len(yte), test_attack_share=float(yte.mean()), accuracy=accuracy_score(yte, p),
                precision=precision_score(yte, p, zero_division=0), recall=recall_score(yte, p, zero_division=0),
                f1=f1_score(yte, p, zero_division=0), far=far, train_min=secs / 60)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--input-dir", default="/kaggle/input"); ap.add_argument("--out", default="results/raw")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44]); ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--model", choices=["lstm", "mlp"], default="lstm"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: a.fraction, a.epochs, a.seeds = 1.0, 1, a.seeds[:1]
    os.makedirs(a.out, exist_ok=True); rows = []
    for s in a.seeds:
        X, y = load_binary(a.input_dir, a.fraction, s); print(f"seed {s}: {X.shape}, attack share {y.mean():.3f}")
        for v in ("paper_order", "train_only"):
            r = run(v, X, y, s, a.model, a.epochs); rows.append(r); print("  ", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "paper_protocol.csv"), index=False)
