#!/usr/bin/env python3
"""make_tables.py -- turns raw results into every table, figure and in-text number of the report.

    python src/make_tables.py --raw results/raw                    # final (multi-seed) results
    python src/make_tables.py --raw results/notebook_seed42     # draft built from the notebook's seed-42 run

Writes to paper/generated/: tab_*.tex, fig_*.pdf and numbers.tex (LaTeX macros used inside the prose).
With one seed the tables show the value only; with >=2 seeds they show mean ± sample SD (ddof=1)."""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="results/raw"); ap.add_argument("--out", default="paper/generated")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
runs = pd.read_csv(f"{a.raw}/all_runs.csv"); pcl = pd.read_csv(f"{a.raw}/perclass.csv")
grid = pd.read_csv(f"{a.raw}/web_grid.csv") if os.path.exists(f"{a.raw}/web_grid.csv") else pd.DataFrame()
meta = json.load(open(f"{a.raw}/meta.json")); classes = meta["classes"]
seeds = sorted(runs.seed.unique()); NS = len(seeds)
BR, XS = "Web Attack - Brute Force", "Web Attack - XSS"

DISP = {"LSTM-70 (cw)": "LSTM-70 (cw)", "MLP-70 (cw)": "MLP-70 (cw)", "MLP-70 (no cw)": "MLP-70 (no cw)", "MLP-40 (cw)": "MLP-40 (cw) [proposed]",
        "MLP-40 (no cw)": "MLP-40 (no cw)", "MLP-40 (cw, Brute x0.5)": r"MLP-40 (cw, Brute$\times$0.5)",
        "MLP-40 (cw, Brute x0.25)": r"MLP-40 (cw, Brute$\times$0.25)", "RandomForest-70": "Random Forest-70",
        "LightGBM-70": "LightGBM-70$^{\\dagger}$", "XGBoost-70": "XGBoost-70"}
KEY = {"LSTM-70 (cw)": "Lstm", "MLP-70 (cw)": "MlpAll", "MLP-70 (no cw)": "MlpAllU", "MLP-40 (cw)": "MlpP", "MLP-40 (no cw)": "MlpU",
       "MLP-40 (cw, Brute x0.5)": "MlpF", "RandomForest-70": "Rf", "LightGBM-70": "Lgbm", "XGBoost-70": "Xgb"}
MAIN = [m for m in DISP if m in set(runs.model) and m != "MLP-40 (cw, Brute x0.25)"]
SCALE = {"accuracy": 100, "macro_precision": 100, "macro_recall": 100, "macro_f1": 100, "weighted_f1": 100, "far": 100,
         "detection_rate": 100, "brute_recall": 100, "xss_recall": 100, "brute_f1": 100, "xss_f1": 100, "val_macro_f1": 100,
         "val_brute_recall": 100, "val_xss_recall": 100, "lat_b512_ms": 1000}   # latency -> microseconds


def stat(model, col):
    v = runs[runs.model == model][col].astype(float).dropna().values * SCALE.get(col, 1)
    if len(v) == 0: return np.nan, np.nan, 0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def fmt(m, s, n, d=2):
    if n == 0 or np.isnan(m): return "--"
    return f"{m:.{d}f}" if n < 2 else f"${m:.{d}f}\\pm{s:.{d}f}$"


def cell(model, col, d=2): return fmt(*stat(model, col), d)


def paired(m1, m2, col):
    r1 = runs[runs.model == m1].set_index("seed")[col].astype(float); r2 = runs[runs.model == m2].set_index("seed")[col].astype(float)
    dff = (r1 - r2).dropna() * SCALE.get(col, 1)
    return (dff.mean(), dff.std(ddof=1) if len(dff) > 1 else np.nan, len(dff)) if len(dff) else (np.nan, np.nan, 0)


seedtxt = f"mean $\\pm$ SD over {NS} seeds ({', '.join(map(str, seeds))})" if NS > 1 else f"single run, seed {seeds[0]}; SD not available"
open(f"{a.out}/tab_seedtxt.tex", "w").write(seedtxt)

# ------------------------------------------------------------------ Table: effectiveness
def table(path, header, rows, colfmt, caption_label=None):
    with open(path, "w") as f:
        f.write("\\begin{tabular}{" + colfmt + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        for r in rows: f.write(r + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

rows = [f"{DISP[m]} & {cell(m,'accuracy')} & {cell(m,'macro_precision')} & {cell(m,'macro_recall')} & {cell(m,'macro_f1')} & {cell(m,'weighted_f1')} & {cell(m,'far',1)}" for m in MAIN]
table(f"{a.out}/tab_main.tex", "Model & Acc. $\\uparrow$ & Macro-P $\\uparrow$ & Macro-R $\\uparrow$ & Macro-F1 $\\uparrow$ & Weighted-F1 $\\uparrow$ & FAR $\\downarrow$", rows, "lcccccc")
rows = [f"{DISP[m]} & {cell(m,'params',0) if stat(m,'params')[2] else '--'} & {cell(m,'size_mb',3)} & {cell(m,'train_min',2)} & {cell(m,'lat_b512_ms',2)} & {cell(m,'lat_b1_ms',2)}" for m in MAIN]
table(f"{a.out}/tab_cost.tex", "Model & Params & Size (MB) & Train (min) & Latency, batch 512 ($\\mu$s/flow) & Latency, batch 1 (ms/flow)", rows, "lccccc")

# ------------------------------------------------------------------ Table: per-class F1
PCM = [m for m in ["LSTM-70 (cw)", "MLP-40 (cw)", "MLP-40 (no cw)", "XGBoost-70"] if m in set(pcl.model)]
def pc_cell(model, c, col="f1"):
    v = pcl[(pcl.model == model) & (pcl["class"] == c)][col].values * 100
    return fmt(v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v), 1) if len(v) else "--"
sup = pcl.drop_duplicates("class").set_index("class")["support"]
rows = [f"{c} & {int(sup[c])} & " + " & ".join(pc_cell(m, c) for m in PCM) for c in classes]
table(f"{a.out}/tab_perclass.tex", "Class & Test flows & " + " & ".join(DISP[m].replace(" [proposed]", "") for m in PCM), rows, "lr" + "c" * len(PCM))

# ------------------------------------------------------------------ Table: Brute-Force / XSS sensitivity (validation)
WM = [m for m in ["MLP-40 (cw)", "MLP-40 (cw, Brute x0.5)", "MLP-40 (cw, Brute x0.25)"] if m in set(runs.model)]
rows = [f"{DISP[m].replace(' [proposed]','')} & {cell(m,'val_macro_f1')} & {cell(m,'val_brute_recall')} & {cell(m,'val_xss_recall')}" for m in WM]
table(f"{a.out}/tab_webweights.tex", "Brute-Force class weight & Val. macro-F1 & Val. Brute-Force recall & Val. XSS recall", rows, "lccc")
regimes = []
if len(grid):
    g = grid.copy(); g["regime"] = np.where(g.val_brute_recall > 0.5, "A", "B")
    for r, lab in (("A", "Brute-Force favoured"), ("B", "XSS favoured")):
        s = g[g.regime == r]
        if len(s):
            regimes.append(f"{lab} & {len(s)} & {100*s.val_brute_recall.mean():.1f} & {100*s.val_xss_recall.mean():.1f} & {100*s.val_macro_f1.min():.2f}--{100*s.val_macro_f1.max():.2f}")
    table(f"{a.out}/tab_webgrid.tex", "Decision regime & Settings & Brute-Force recall (\\%) & XSS recall (\\%) & Val. macro-F1 range (\\%)", regimes, "lcccc")
    both = int(((g.val_brute_recall > 0.5) & (g.val_xss_recall > 0.5)).sum())
else:
    both = 0

# ------------------------------------------------------------------ merged web-attack analysis from confusion matrices
def cmf(cm):
    tp = np.diag(cm).astype(float); P = tp / cm.sum(0).clip(1); R = tp / cm.sum(1).clip(1); return (2*P*R/(P+R+1e-12))
def merged_macro_f1(cm, i, j):
    # relabel class j as class i in both truth and prediction, then drop class j
    n = cm.shape[0]; mp = [i if k == j else k for k in range(n)]
    keep = [k for k in range(n) if k != j]; new = np.zeros((len(keep), len(keep)))
    idx = {k: keep.index(mp[k]) for k in range(n)}
    for r in range(n):
        for c in range(n): new[idx[r], idx[c]] += cm[r, c]
    return cmf(new).mean()
bi, xi = classes.index(BR), classes.index(XS)
safe = lambda m, s: f"{a.raw}/confusion/" + m.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("×", "x") + f"__seed{s}.npy"
mrows, mstats = [], {}
for m in [x for x in MAIN]:
    v0, v1 = [], []
    for s in seeds:
        p = safe(m, s)
        if os.path.exists(p):
            cm = np.load(p); v0.append(cmf(cm).mean() * 100); v1.append(merged_macro_f1(cm, bi, xi) * 100)
    if v0:
        f = lambda v: fmt(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan, len(v))
        mrows.append(f"{DISP[m]} & {f(v0)} & {f(v1)} & {np.mean(v1) - np.mean(v0):+.2f}"); mstats[KEY[m]] = (np.mean(v0), np.mean(v1))
table(f"{a.out}/tab_merged.tex", "Model & Macro-F1, 12 classes (\\%) & Macro-F1, web attacks merged, 11 classes (\\%) & Gain (points)", mrows, "lccc")

# ------------------------------------------------------------------ Figures
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"LSTM-70 (cw)": "#b2182b", "MLP-70 (cw)": "#92c5de", "MLP-70 (no cw)": "#74add1", "MLP-40 (cw)": "#2166ac", "MLP-40 (no cw)": "#4393c3",
       "MLP-40 (cw, Brute x0.5)": "#053061", "RandomForest-70": "#1b7837", "LightGBM-70": "#5aae61", "XGBoost-70": "#a6dba0"}
fig, ax = plt.subplots(figsize=(4.6, 3.1))
for m in [q for q in MAIN if q != "LightGBM-70"]:   # diverged run, see text
    x, xs, nx = stat(m, "lat_b512_ms"); y, ys, ny = stat(m, "macro_f1")
    if nx == 0 or ny == 0: continue
    ax.errorbar(x, y, xerr=None if np.isnan(xs) else xs, yerr=None if np.isnan(ys) else ys, fmt="o", color=COL[m], ms=5, capsize=2)
    ax.annotate(DISP[m].replace("[proposed]", "").replace("$\\times$", "x").strip(), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
ax.set_xscale("log"); ax.set_xlabel("Inference latency, batch 512 ($\\mu$s per flow, log scale; lower is better)")
ax.set_ylabel("Macro-F1 on test set (%; higher is better)"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(f"{a.out}/fig_tradeoff.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 3.3)); w = 0.8 / max(len(PCM), 1)
for k, m in enumerate(PCM):
    mu, sd = [], []
    for c in classes:
        v = pcl[(pcl.model == m) & (pcl["class"] == c)].f1.values * 100; mu.append(v.mean()); sd.append(v.std(ddof=1) if len(v) > 1 else 0)
    ax.bar(np.arange(len(classes)) + k * w, mu, w, yerr=sd if NS > 1 else None, label=DISP[m].replace(" [proposed]", "").replace("$\\times$", "x"), color=COL[m], capsize=1.5)
ax.set_xticks(np.arange(len(classes)) + w * (len(PCM) - 1) / 2); ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=6.5)
ax.set_ylabel("Per-class F1 (%, higher is better)"); ax.set_xlabel("Traffic class"); ax.set_ylim(0, 122); ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper center"); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(f"{a.out}/fig_perclass.pdf"); plt.close(fig)

FM = "MLP-40 (cw, Brute x0.5)"; cms = [np.load(safe(FM, s)) for s in seeds if os.path.exists(safe(FM, s))]
cmn = np.mean([c / c.sum(1, keepdims=True) for c in cms], 0) * 100
fig, ax = plt.subplots(figsize=(5.6, 4.6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
for i in range(len(classes)):
    for j in range(len(classes)):
        if cmn[i, j] >= 0.5: ax.text(j, i, f"{cmn[i,j]:.0f}", ha="center", va="center", fontsize=5.5, color="white" if cmn[i, j] > 55 else "black")
ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=6); ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=6)
ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); cb = fig.colorbar(im, fraction=.046, label="Share of actual class (%)")
fig.tight_layout(); fig.savefig(f"{a.out}/fig_confusion.pdf"); plt.close(fig)

ksw = {}
for m in runs.model.unique():
    if m.startswith("MLP-") and "Brute" not in m:
        k = int(m.split("-")[1].split()[0]); ksw.setdefault("cw" if "(cw)" in m else "no cw", {})[k] = m
has_k = all(len(d) >= 3 for d in ksw.values()) and len(ksw) == 2
if has_k:
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for lab, d in ksw.items():
        ks = sorted(d); mu = [stat(d[k], "macro_f1")[0] for k in ks]; sd = [stat(d[k], "macro_f1")[1] for k in ks]
        ax.errorbar(ks, mu, yerr=None if NS == 1 else sd, marker="o", capsize=2, label=f"MLP, {lab}")
    ax.set_xlabel("Number of retained features $K$"); ax.set_ylabel("Macro-F1 on test set (%; higher is better)"); ax.legend(frameon=False, fontsize=7); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_ksweep.pdf"); plt.close(fig)

# ------------------------------------------------------------------ macros for the prose
macro = {}
def M(name, val): macro[name] = val
M("TabSeed", seedtxt); M("nSeeds", str(NS)); M("seedList", ", ".join(map(str, seeds)))
M("SeedPhrase", f"{NS} seeds ({', '.join(map(str, seeds))})" if NS > 1 else f"a single seed ({seeds[0]})")
for m, k in KEY.items():
    if m not in set(runs.model): continue
    for mac, col, d in [("Acc", "accuracy", 2), ("MFone", "macro_f1", 2), ("MP", "macro_precision", 2), ("MR", "macro_recall", 2),
                        ("WFone", "weighted_f1", 2), ("Far", "far", 1), ("Det", "detection_rate", 2), ("Params", "params", 0),
                        ("Size", "size_mb", 3), ("Train", "train_min", 2), ("LatB", "lat_b512_ms", 2), ("LatOne", "lat_b1_ms", 2),
                        ("BruteR", "brute_recall", 1), ("XssR", "xss_recall", 1), ("BruteF", "brute_f1", 1), ("XssF", "xss_f1", 1)]:
        M(mac + k, cell(m, col, d))
def diff(name, m1, m2, col, d=2, ratio=False):
    if ratio:
        x, y = stat(m1, col)[0], stat(m2, col)[0]; M(name, "--" if np.isnan(x) or np.isnan(y) else f"{x/y:.1f}"); return
    mu, sd, n = paired(m1, m2, col); M(name, "--" if n == 0 else (f"{mu:+.{d}f}" if n < 2 else f"${mu:+.{d}f}\\pm{sd:.{d}f}$"))
P_, L_, A_, U_, F_ = "MLP-40 (cw)", "LSTM-70 (cw)", "MLP-70 (cw)", "MLP-40 (no cw)", "MLP-40 (cw, Brute x0.5)"
for nm, c in [("Acc", "accuracy"), ("MFone", "macro_f1"), ("MR", "macro_recall")]:
    diff(f"d{nm}PL", P_, L_, c); diff(f"d{nm}PA", P_, A_, c); diff(f"d{nm}UP", U_, P_, c); diff(f"d{nm}FP", F_, P_, c)
V_ = "MLP-70 (no cw)"
for nm, c in [("Acc", "accuracy"), ("MFone", "macro_f1")]:
    diff(f"d{nm}UL", U_, L_, c); diff(f"d{nm}UV", U_, V_, c)
    if "RandomForest-70" in set(runs.model): diff(f"d{nm}RfV", "RandomForest-70", V_, c)
    if "XGBoost-70" in set(runs.model): diff(f"d{nm}XgbV", "XGBoost-70", V_, c)
diff("RatioLatOneLP", L_, P_, "lat_b1_ms", ratio=True)
diff("dFarUP", U_, P_, "far", 1); diff("dFarPL", P_, L_, "far", 1)
diff("RatioTrainLP", L_, P_, "train_min", ratio=True); diff("RatioLatLP", L_, P_, "lat_b512_ms", ratio=True)
diff("RatioParamsLP", L_, P_, "params", ratio=True)
# confusion-matrix based numbers (final model)
cmsum = np.sum(cms, 0); ben = cmsum[0] / cmsum[0].sum() * 100
order = [j for j in np.argsort(-ben) if j != 0][:3]
for t, j in zip("ABC", order): M(f"BenTop{t}", classes[j]); M(f"BenTop{t}Pct", f"{ben[j]:.1f}")
M("BenOtherPct", f"{100 - ben[0] - sum(ben[j] for j in order):.1f}")
brow = cmsum[bi] / cmsum[bi].sum() * 100; M("BruteToXss", f"{brow[xi]:.1f}"); M("BruteToSsh", f"{brow[classes.index('SSH-Patator')]:.1f}"); M("BruteStay", f"{brow[bi]:.1f}")
xrow = cmsum[xi] / cmsum[xi].sum() * 100; M("XssStay", f"{xrow[xi]:.1f}")
nb = cmsum[0].sum(); na = cmsum[1:].sum(); tn = cmsum[0, 0]; tp_any = na - cmsum[1:, 0].sum()
M("BinAcc", f"{100 * (tn + tp_any) / (nb + na):.2f}"); M("BenShareTest", f"{100 * nb / (nb + na):.1f}")
fa = 1 - tn / nb; dr = tp_any / na
BEN_RAW, TOT_RAW = 2273097, 2830743     # BENIGN / all flows in the 8 CICIDS2017 CSV files (notebook, cell 4 output)
pb = BEN_RAW / TOT_RAW; prec = dr * (1 - pb) / (dr * (1 - pb) + fa * pb)
M("BenShareRaw", f"{100*pb:.1f}"); M("DepPrec", f"{100*prec:.1f}"); M("DepFPperK", f"{1000*pb*fa:.0f}"); M("DepTPperK", f"{1000*(1-pb)*dr:.0f}")

# base-rate (deployment) precision for every model that has confusion matrices
for m, k in KEY.items():
    cs = [np.load(safe(m, sd)) for sd in seeds if os.path.exists(safe(m, sd))]
    if not cs: continue
    cm_ = np.sum(cs, 0); fa_ = 1 - cm_[0, 0] / cm_[0].sum(); dr_ = 1 - cm_[1:, 0].sum() / cm_[1:].sum()
    M("DepPrec" + k, f"{100 * dr_ * (1 - pb) / (dr_ * (1 - pb) + fa_ * pb):.1f}")
    M("BinAccModel" + k, f"{100 * ((1 - fa_) * nb / (nb + na) + dr_ * na / (nb + na)):.1f}")
M("WebMergeGain", f"{mstats[KEY[F_]][1] - mstats[KEY[F_]][0]:.1f}" if KEY[F_] in mstats else "--")
M("WebMergeFrom", f"{mstats[KEY[F_]][0]:.1f}" if KEY[F_] in mstats else "--"); M("WebMergeTo", f"{mstats[KEY[F_]][1]:.1f}" if KEY[F_] in mstats else "--")
M("GridN", str(len(grid[["brute_adj","xss_adj"]].drop_duplicates())) if len(grid) else "0"); M("GridBoth", str(int(both)))
M("ValMFoneRange", f"{100*grid.val_macro_f1.min():.2f}--{100*grid.val_macro_f1.max():.2f}" if len(grid) else "--")

# ------------------------------------------------------------------ optional: replication of the original paper's binary protocol
pp_path = f"{a.raw}/paper_protocol.csv"; has_pp = os.path.exists(pp_path)
if has_pp:
    pp = pd.read_csv(pp_path); rows = []; ns_pp = pp.seed.nunique()
    for v, lab in (("paper_order", "SMOTE before split (paper order)"), ("train_only", "SMOTE on training split only")):
        g = pp[pp.variant == v]
        f = lambda c: fmt(g[c].mean() * 100, g[c].std(ddof=1) * 100 if len(g) > 1 else np.nan, len(g), 2)
        rows.append(f"{lab} & {f('test_attack_share')} & {f('accuracy')} & {f('precision')} & {f('recall')} & {f('f1')} & {f('far')}")
        k = "PO" if v == "paper_order" else "TO"
        for mac, c in (("Acc", "accuracy"), ("Prec", "precision"), ("Rec", "recall"), ("Fone", "f1"), ("Far", "far"), ("Share", "test_attack_share")): M(mac + k, f(c))
    table(f"{a.out}/tab_paper.tex", "Protocol & Attack share of test set & Acc. \\up & Precision \\up & Recall \\up & F1 \\up & FAR \\down", rows, "lcccccc")
    M("PaperSeeds", str(ns_pp))
with open(f"{a.out}/numbers.tex", "w") as f:
    f.write("% AUTO-GENERATED by src/make_tables.py -- do not edit\n")
    for k, v in macro.items(): f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    f.write("\\newif\\ifmulti\\%s\n\\newif\\ifksweep\\%s\n" % ("multitrue" if NS >= 3 else "multifalse", "ksweeptrue" if has_k else "ksweepfalse"))
    f.write("\\newif\\ifpaperproto\\%s\n" % ("paperprototrue" if has_pp else "paperprotofalse"))
    f.write("\\newif\\iftrees\\%s\n" % ("treestrue" if any(m in set(runs.model) for m in ("RandomForest-70", "LightGBM-70", "XGBoost-70")) else "treesfalse"))
print(f"[make_tables] {a.raw}: {NS} seed(s), {len(MAIN)} main models, ksweep={has_k}, wrote {len(macro)} macros -> {a.out}")
