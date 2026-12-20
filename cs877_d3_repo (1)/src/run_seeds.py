#!/usr/bin/env python3
"""
run_seeds.py -- regenerates ALL raw results for the CS877 Deliverable 3 report.

Pipeline (identical to the project notebook, but repeated over several seeds):
  1. Stream the 8 CICIDS2017 CSV files, keep at most MAX_PER_CLASS flows per class
     (reservoir sampling, DATA_SEED fixed so every seed sees the same sample).
  2. Drop classes with < MIN_SAMPLES flows (Infiltration, SQL Injection, Heartbleed) -> 12 classes.
  3. For every seed: stratified 70/15/15 split -> median imputation -> drop constant features
     -> Min-Max scaling -> SelectKBest(f_classif, k) ; ALL fitted on the training split only.
  4. Train / evaluate: LSTM-70, MLP-{10,20,40,70} with and without class weights,
     the Brute-Force weight sweep, the logit-bias grid, and RF / LightGBM / XGBoost.
  5. Write raw results to <out>/ (all_runs.csv, perclass.csv, web_grid.csv, confusion/*.npy).

The seed controls the split, weight initialisation, dropout, batch order and tree randomness.
It does NOT change the 50k-per-class subsample (that is fixed by DATA_SEED=42, as in the notebook).

Usage (Kaggle, CICIDS2017 attached as input):
    python src/run_seeds.py --seeds 42 43 44 --out results/raw
Quick end-to-end smoke test on synthetic data:
    python tests/make_synthetic.py /tmp/fake_cicids && python src/run_seeds.py --input-dir /tmp/fake_cicids --smoke --out /tmp/smoke
"""
import argparse, os, sys, time, json, pickle, platform, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA_SEED = 42
BRUTE = "Web Attack - Brute Force"
XSS = "Web Attack - XSS"


# ----------------------------------------------------------------------------- data
def load_sample(input_dir, max_per_class, chunk_size, cache_path):
    if cache_path and os.path.exists(cache_path):
        print("Loading cached sample:", cache_path)
        return pd.read_pickle(cache_path)
    paths = []
    for root, _, files in os.walk(input_dir):
        paths += [os.path.join(root, f) for f in files if f.lower().endswith(".csv")]
    if not paths:
        raise FileNotFoundError(f"No CSV files under {input_dir}")
    rng = np.random.default_rng(DATA_SEED)
    reservoirs, seen = {}, {}
    for path in sorted(paths):
        print("Reading", os.path.basename(path))
        for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False,
                                 encoding="utf-8-sig", encoding_errors="replace"):
            chunk.columns = chunk.columns.str.strip().str.replace("\ufeff", "", regex=False)
            lab = next((c for c in chunk.columns if c.lower() == "label"), None)
            if lab is None:
                continue
            if lab != "Label":
                chunk = chunk.rename(columns={lab: "Label"})
            chunk = chunk.dropna(subset=["Label"]).copy()
            chunk["Label"] = (chunk["Label"].astype(str).str.strip()
                              .str.replace("\ufffd", "-", regex=False))
            chunk = chunk[chunk["Label"] != ""]
            for label, group in chunk.groupby("Label", sort=False):
                group = group.reset_index(drop=True)
                old_seen = seen.get(label, 0)
                new_seen = old_seen + len(group)
                old = reservoirs.get(label, group.iloc[0:0].copy())
                keep_total = min(max_per_class, new_seen)
                keep_old = int(rng.hypergeometric(ngood=old_seen, nbad=len(group), nsample=keep_total))
                keep_new = keep_total - keep_old
                r_old = old.sample(n=keep_old, random_state=int(rng.integers(0, 2**31 - 1))) if keep_old > 0 else old.iloc[0:0]
                r_new = group.sample(n=keep_new, random_state=int(rng.integers(0, 2**31 - 1))) if keep_new > 0 else group.iloc[0:0]
                reservoirs[label] = pd.concat([r_old, r_new], ignore_index=True)
                seen[label] = new_seen
    df = pd.concat(list(reservoirs.values()), ignore_index=True, sort=False)
    df = df.sample(frac=1, random_state=DATA_SEED).reset_index(drop=True)
    df.attrs["seen_counts"] = seen
    if cache_path:
        df.to_pickle(cache_path)
    return df


def prepare_frame(df, min_samples):
    counts = df["Label"].value_counts()
    keep = counts[counts >= min_samples].index.tolist()
    dropped = counts[counts < min_samples].to_dict()
    df = df[df["Label"].isin(keep)].copy()
    feats = [c for c in df.columns if c not in ("Label", "Source_File", "Target")]
    for c in feats:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    empty = [c for c in feats if df[c].isna().all()]
    df = df.drop(columns=empty)
    feats = [c for c in feats if c not in empty]
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(df["Label"]).astype("int32"), index=df.index)
    return df[feats].reset_index(drop=True), y.reset_index(drop=True), le, dropped


def split_and_scale(X, y, seed, k_list):
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=seed, stratify=ytmp)
    imp = SimpleImputer(strategy="median")
    Xtr, Xva, Xte = imp.fit_transform(Xtr), imp.transform(Xva), imp.transform(Xte)
    mask = np.nanmax(Xtr, axis=0) > np.nanmin(Xtr, axis=0)
    Xtr, Xva, Xte = Xtr[:, mask], Xva[:, mask], Xte[:, mask]
    names = np.array(X.columns)[mask]
    sc = MinMaxScaler()
    Xtr, Xva, Xte = [a.astype("float32") for a in (sc.fit_transform(Xtr), sc.transform(Xva), sc.transform(Xte))]
    data = {"all": (Xtr, Xva, Xte, names)}
    for k in k_list:
        kk = min(k, Xtr.shape[1])
        if kk == Xtr.shape[1]:
            continue
        sel = SelectKBest(f_classif, k=kk).fit(Xtr, ytr)
        data[k] = (sel.transform(Xtr).astype("float32"), sel.transform(Xva).astype("float32"),
                   sel.transform(Xte).astype("float32"), names[sel.get_support()])
    return data, ytr.to_numpy(), yva.to_numpy(), yte.to_numpy()


# ----------------------------------------------------------------------------- metrics
def metrics_from_pred(y, p, n_cls, benign_id, brute_id, xss_id):
    from sklearn.metrics import precision_recall_fscore_support as prfs, accuracy_score, confusion_matrix
    labels = np.arange(n_cls)
    P, R, F, S = prfs(y, p, labels=labels, zero_division=0)
    _, _, wF, _ = prfs(y, p, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    att = y != benign_id
    out = dict(accuracy=accuracy_score(y, p), macro_precision=P.mean(), macro_recall=R.mean(),
               macro_f1=F.mean(), weighted_f1=wF,
               far=float(np.mean(p[~att] != benign_id)),            # benign flagged as any attack
               detection_rate=float(np.mean(p[att] != benign_id)),  # attack flagged as any attack
               brute_recall=R[brute_id], brute_f1=F[brute_id], xss_recall=R[xss_id], xss_f1=F[xss_id])
    return out, (P, R, F, S), cm


# ----------------------------------------------------------------------------- models
def build_mlp(n_in, n_cls):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, Dense, Dropout
    m = Sequential([Input(shape=(n_in,)), Dense(128, activation="relu"), Dropout(0.25),
                    Dense(64, activation="relu"), Dropout(0.20), Dense(n_cls, activation="softmax")])
    return m


def build_lstm(n_in, n_cls):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
    return Sequential([Input(shape=(n_in, 1)), LSTM(64), Dropout(0.30), Dense(64, activation="relu"),
                       Dropout(0.20), Dense(n_cls, activation="softmax")])


HIST_ROWS = []


def train_keras(model, Xtr, ytr, Xva, yva, cw, seed, epochs, tag=None):
    import tensorflow as tf
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
           ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
    t0 = time.perf_counter()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=512,
                  class_weight=cw, callbacks=cbs, verbose=0)
    if tag is not None:
        for k in range(len(h.history["loss"])):
            HIST_ROWS.append(dict(seed=tag[1], model=tag[0], epoch=k + 1, accuracy=h.history["accuracy"][k], loss=h.history["loss"][k],
                                  val_accuracy=h.history["val_accuracy"][k], val_loss=h.history["val_loss"][k]))
    return time.perf_counter() - t0, len(h.history["loss"])


def keras_predict_fns(model, n_extra_dims):
    import tensorflow as tf
    @tf.function(reduce_retracing=True)
    def one(x):
        return model(x, training=False)
    return (lambda X: model.predict(X, batch_size=512, verbose=0)), (lambda x: one(tf.constant(x)))


def latency(batch_fn, single_fn, X, repeats=5, n_single=300):
    n = min(20000, len(X))
    Xb = X[:n]
    batch_fn(Xb[:1024])
    ts = []
    for _ in range(repeats):
        t = time.perf_counter(); batch_fn(Xb); ts.append(time.perf_counter() - t)
    b512 = float(np.median(ts)) / n * 1000
    m = min(n_single, n)
    for i in range(10):
        single_fn(X[i:i + 1])
    t = time.perf_counter()
    for i in range(m):
        single_fn(X[i:i + 1])
    b1 = (time.perf_counter() - t) / m * 1000
    return b512, b1


def run_keras_model(name, kind, data_key, data, ytr, yva, yte, cw, seed, args, ctx, store):
    import tensorflow as tf
    Xtr, Xva, Xte, _ = data[data_key]
    n_cls = ctx["n_cls"]
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    if kind == "lstm":
        model = build_lstm(Xtr.shape[1], n_cls)
        r = lambda a: a.reshape(a.shape[0], a.shape[1], 1)
        Xtr, Xva, Xte = r(Xtr), r(Xva), r(Xte)
    else:
        model = build_mlp(Xtr.shape[1], n_cls)
    secs, ep = train_keras(model, Xtr, ytr, Xva, yva, cw, seed, args.epochs, tag=(name, seed))
    pva = np.argmax(model.predict(Xva, batch_size=2048, verbose=0), 1)
    prob_te = model.predict(Xte, batch_size=2048, verbose=0)
    pte = np.argmax(prob_te, 1)
    bf, sf = keras_predict_fns(model, kind == "lstm")
    b512, b1 = latency(bf, sf, Xte, repeats=args.latency_repeats)
    path = os.path.join(args.out, f"_tmp_{os.getpid()}.keras"); model.save(path)
    size = os.path.getsize(path) / 2**20; os.remove(path)
    store(name, seed, data_key, Xtr.shape[1], ytr, yva, yte, pva, pte, secs, ep,
          model.count_params(), size, b512, b1)


def run_tree_model(name, model, data, ytr, yva, yte, seed, store):
    Xtr, Xva, Xte, _ = data["all"]
    t0 = time.perf_counter(); model.fit(Xtr, ytr); secs = time.perf_counter() - t0
    pva, pte = model.predict(Xva), model.predict(Xte)
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass
    n = min(20000, len(Xte))
    model.predict(Xte[:1024])
    ts = []
    for _ in range(3):
        t = time.perf_counter(); model.predict(Xte[:n]); ts.append(time.perf_counter() - t)
    b512 = float(np.median(ts)) / n * 1000
    m = min(200, n); t = time.perf_counter()
    for i in range(m):
        model.predict(Xte[i:i + 1])
    b1 = (time.perf_counter() - t) / m * 1000
    size = len(pickle.dumps(model)) / 2**20
    store(name, seed, "all", Xtr.shape[1], ytr, yva, yte, np.asarray(pva), np.asarray(pte), secs, np.nan,
          np.nan, size, b512, b1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="/kaggle/input")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--max-per-class", type=int, default=50000)
    ap.add_argument("--min-samples", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--latency-repeats", type=int, default=5)
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--skip-trees", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny/fast run to test the pipeline")
    args = ap.parse_args()
    if args.smoke:
        args.max_per_class, args.min_samples, args.epochs, args.latency_repeats = 400, 50, 2, 2
        args.seeds = args.seeds[:2]
    os.makedirs(os.path.join(args.out, "confusion"), exist_ok=True)

    df = load_sample(args.input_dir, args.max_per_class, 100000, os.path.join(args.out, "sample_cache.pkl"))
    X, y, le, dropped = prepare_frame(df, args.min_samples)
    classes = list(le.classes_); n_cls = len(classes)
    benign_id, brute_id, xss_id = classes.index("BENIGN"), classes.index(BRUTE), classes.index(XSS)
    print(f"{len(X)} flows, {X.shape[1]} raw features, {n_cls} classes; dropped small classes: {dropped}")

    import tensorflow as tf, sklearn
    from sklearn.utils.class_weight import compute_class_weight
    have = bool(df.attrs.get('seen_counts')) or not os.path.exists(os.path.join(args.out, 'class_counts.csv'))
    cc = df['Label'].value_counts().rename_axis('label').reset_index(name='kept'); cc['raw_flows'] = cc['label'].map(df.attrs.get('seen_counts', {})).fillna(cc['kept']).astype(int)
    cc['used_in_12class'] = ~cc['label'].isin(dropped.keys()); 
    if have: cc.to_csv(os.path.join(args.out, 'class_counts.csv'), index=False)
    meta = dict(classes=classes, dropped_classes={k: int(v) for k, v in dropped.items()}, seeds=args.seeds,
                n_flows=int(len(X)), data_seed=DATA_SEED, python=platform.python_version(),
                tensorflow=tf.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
                gpus=[d.name for d in tf.config.list_physical_devices("GPU")], args=vars(args))
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)

    runs, perclass, grid = [], [], []

    def store(name, seed, dkey, n_feat, ytr, yva, yte, pva, pte, secs, ep, params, size, b512, b1):
        m, (P, R, F, S), cm = metrics_from_pred(yte, pte, n_cls, benign_id, brute_id, xss_id)
        mv, _, _ = metrics_from_pred(yva, pva, n_cls, benign_id, brute_id, xss_id)
        runs.append(dict(seed=seed, model=name, n_features=n_feat, **m, val_macro_f1=mv["macro_f1"],
                         val_brute_recall=mv["brute_recall"], val_xss_recall=mv["xss_recall"],
                         params=params, size_mb=size, train_min=secs / 60, epochs=ep,
                         lat_b512_ms=b512, lat_b1_ms=b1))
        for i, c in enumerate(classes):
            perclass.append(dict(seed=seed, model=name, **{"class": c}, precision=P[i], recall=R[i], f1=F[i], support=int(S[i])))
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("×", "x")
        np.save(os.path.join(args.out, "confusion", f"{safe}__seed{seed}.npy"), cm)
        print(f"  [{name}] seed={seed} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
              f"train={secs/60:.2f}min lat512={b512:.4f}ms lat1={b1:.3f}ms")
        # flush after every model so a crash never loses finished work
        pd.DataFrame(runs).to_csv(os.path.join(args.out, "all_runs.csv"), index=False)
        pd.DataFrame(perclass).to_csv(os.path.join(args.out, "perclass.csv"), index=False)
        pd.DataFrame(HIST_ROWS).to_csv(os.path.join(args.out, "history.csv"), index=False)

    K_LIST = [10, 20, 40]
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        data, ytr, yva, yte = split_and_scale(X, y, seed, K_LIST)
        n_all = data["all"][0].shape[1]
        if n_all != 70:
            print(f"  note: {n_all} non-constant features for this split (notebook seed 42 had 70)")
        cls_ids = np.unique(ytr)
        w = compute_class_weight("balanced", classes=cls_ids, y=ytr)
        cw = {int(c): float(x) for c, x in zip(cls_ids, w)}

        # sweep: K in {10,20,40,all} x {class-weighted, unweighted}
        for key in K_LIST + ["all"]:
            if key not in data:
                continue
            label = 70 if key == "all" else key
            for use_cw in (True, False):
                name = f"MLP-{label} ({'cw' if use_cw else 'no cw'})"
                run_keras_model(name, "mlp", key, data, ytr, yva, yte, cw if use_cw else None, seed, args, dict(n_cls=n_cls), store)

        # Brute-force weight sweep on the 40-feature model (+ bias grid on validation scores for x0.5)
        Xtr40, Xva40, Xte40, _ = data[40]
        for mult in (0.5, 0.25):
            import tensorflow as tf
            cw2 = dict(cw); cw2[brute_id] = cw[brute_id] * mult
            name = f"MLP-40 (cw, Brute x{mult})"
            tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
            model = build_mlp(Xtr40.shape[1], n_cls)
            secs, ep = train_keras(model, Xtr40, ytr, Xva40, yva, cw2, seed, args.epochs)
            pva_prob = model.predict(Xva40, batch_size=2048, verbose=0)
            pte = np.argmax(model.predict(Xte40, batch_size=2048, verbose=0), 1)
            bf, sf = keras_predict_fns(model, False)
            b512, b1 = latency(bf, sf, Xte40, repeats=args.latency_repeats)
            store(name, seed, 40, Xtr40.shape[1], ytr, yva, yte, np.argmax(pva_prob, 1), pte, secs, ep,
                  model.count_params(), np.nan, b512, b1)
            if mult == 0.5:
                logs = np.log(np.clip(pva_prob, 1e-8, 1.0))
                from sklearn.metrics import f1_score, recall_score, accuracy_score
                for bb in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
                    for xx in (-0.5, 0.0, 0.5, 1.0):
                        s = logs.copy(); s[:, brute_id] += bb; s[:, xss_id] += xx
                        p = np.argmax(s, 1)
                        grid.append(dict(seed=seed, brute_adj=bb, xss_adj=xx,
                                         val_accuracy=accuracy_score(yva, p),
                                         val_macro_f1=f1_score(yva, p, average="macro", zero_division=0),
                                         val_brute_recall=recall_score(yva, p, labels=[brute_id], average="macro", zero_division=0),
                                         val_xss_recall=recall_score(yva, p, labels=[xss_id], average="macro", zero_division=0)))
                pd.DataFrame(grid).to_csv(os.path.join(args.out, "web_grid.csv"), index=False)

        # sequence baseline on all features
        if not args.skip_lstm:
            run_keras_model("LSTM-70 (cw)", "lstm", "all", data, ytr, yva, yte, cw, seed, args, dict(n_cls=n_cls), store)

        # tree ensembles (no class weights; library defaults except n_estimators)
        if not args.skip_trees:
            Xtr, Xva, Xte, _ = data["all"]
            from sklearn.ensemble import RandomForestClassifier
            run_tree_model("RandomForest-70", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
                           data, ytr, yva, yte, seed, store)
            try:
                import lightgbm as lgb
                run_tree_model("LightGBM-70", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, random_state=seed,
                               n_jobs=-1, verbose=-1), data, ytr, yva, yte, seed, store)
            except ImportError:
                print("  lightgbm not installed -> skipped")
            try:
                import xgboost as xgb
                run_tree_model("XGBoost-70", xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6,
                               tree_method="hist", random_state=seed, n_jobs=-1), data, ytr, yva, yte, seed, store)
            except ImportError:
                print("  xgboost not installed -> skipped")
        if seed == args.seeds[0]:
            pd.DataFrame({"selected_feature_k40": data[40][3]}).to_csv(os.path.join(args.out, "selected_features_seed%d.csv" % seed), index=False)

    print("\nDone. Raw results in", args.out)


if __name__ == "__main__":
    main()
