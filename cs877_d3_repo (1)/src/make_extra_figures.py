#!/usr/bin/env python3
"""Extra figures: pipeline diagram, class distribution, training curves.  python src/make_extra_figures.py --raw results/notebook_seed42"""
import argparse, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="results/raw"); ap.add_argument("--out", default="paper/generated"); a = ap.parse_args()
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

# 1. pipeline diagram (static: describes the protocol implemented in src/run_seeds.py)
fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(1, 26)
boxes = [("8 CICIDS2017\nCSV files\n2.83 M flows", 1, "#d9d9d9"), ("Cap 50k per class,\ndrop classes <300:\n239,548 flows,\n12 classes", 17, "#d9d9d9"),
         ("Stratified split\n70 / 15 / 15\n(seeded)", 36, "#fddbc7"), ("Fit on TRAIN only:\nimpute, Min-Max,\nANOVA-F\n(70 -> 40 feat.)", 52, "#fddbc7"),
         ("Train: LSTM-70,\nMLP-70, MLP-40\n(+/- class weights)", 70, "#92c5de"), ("Test set:\nacc, macro-F1,\nFAR, latency", 87, "#b8e186")]
for t, x, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 8), 12.5, 15, boxstyle="round,pad=0.4", fc=c, ec="k", lw=.6)); ax.text(x + 6.25, 15.5, t, ha="center", va="center", fontsize=6.4)
for x in (13.9, 29.9, 48.9, 64.9, 82.9):
    ax.annotate("", xy=(x + 3.6, 15.5), xytext=(x, 15.5), arrowprops=dict(arrowstyle="->", lw=.8))
ax.text(30, 3, "No oversampling, no IP features, no statistic computed on validation/test data", fontsize=7, style="italic")
fig.tight_layout(); fig.savefig(f"{a.out}/fig_pipeline.pdf"); plt.close(fig)

# 2. class distribution (counts printed by the notebook, cell 4)
cc = pd.read_csv(f"{a.raw}/class_counts.csv") if os.path.exists(f"{a.raw}/class_counts.csv") else pd.read_csv("results/notebook_seed42/class_counts.csv")
cc = cc.sort_values("raw_flows", ascending=False)
fig, ax = plt.subplots(figsize=(6.4, 3.0)); x = np.arange(len(cc))
ax.bar(x - .2, cc.raw_flows, .4, color="#bbbbbb", label="Flows in the 8 files"); ax.bar(x + .2, cc.kept, .4, color=["#2166ac" if u else "#b2182b" for u in cc.used_in_12class], label="Flows kept (cap 50,000; red = class dropped)")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(cc.label, rotation=45, ha="right", fontsize=6.5); ax.set_ylabel("Number of flows (log scale)"); ax.set_xlabel("Traffic class")
ax.legend(frameon=False, fontsize=6.5); ax.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(f"{a.out}/fig_classdist.pdf"); plt.close(fig)

# 3. training curves (mean over seeds if several)
hp = f"{a.raw}/history.csv" if os.path.exists(f"{a.raw}/history.csv") else "results/notebook_seed42/history.csv"
if os.path.exists(hp):
    h = pd.read_csv(hp); models = [m for m in ["LSTM-70 (cw)", "MLP-70 (cw)", "MLP-40 (cw)", "MLP-40 (no cw)"] if m in set(h.model)]
    col = {"LSTM-70 (cw)": "#b2182b", "MLP-70 (cw)": "#92c5de", "MLP-40 (cw)": "#2166ac", "MLP-40 (no cw)": "#4393c3"}
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for m in models:
        g = h[h.model == m].groupby("epoch")[["val_accuracy", "val_loss"]].mean()
        axs[0].plot(g.index, g.val_accuracy * 100, marker="o", ms=2.5, color=col[m], label=m); axs[1].plot(g.index, g.val_loss, marker="o", ms=2.5, color=col[m], label=m)
    axs[0].set_ylabel("Validation accuracy (%, higher is better)"); axs[1].set_ylabel("Validation loss (lower is better)")
    for x_ in axs: x_.set_xlabel("Training epoch"); x_.grid(alpha=.25)
    axs[0].legend(frameon=False, fontsize=6.5); fig.tight_layout(); fig.savefig(f"{a.out}/fig_curves.pdf"); plt.close(fig)
print("extra figures written to", a.out)
