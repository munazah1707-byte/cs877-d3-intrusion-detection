# CS877 Deliverable 3 – Results & Discussion (CICIDS2017: LSTM vs MLP vs tree ensembles)
Student: Munazza Sultan, Reg. No. 624373. Release tag: `d3-final`.
Requirements: Python 3.10+, TensorFlow >= 2.15, scikit-learn, pandas, matplotlib, lightgbm, xgboost, imbalanced-learn; LaTeX with `elsarticle`.
Data: CICIDS2017 "MachineLearningCVE" CSVs (8 files, not included; Kaggle dataset).

## Regenerate raw results (already included in `results/raw/`)
| Raw file(s) | Command |
|---|---|
| `all_runs.csv`, `perclass.csv`, `web_grid.csv`, `confusion/*.npy`, `meta.json` | `python src/run_seeds.py --input-dir <CICIDS2017 folder> --seeds 42 43 44 --out results/raw` |
| `paper_protocol.csv` | `python src/replicate_paper_protocol.py --input-dir <CICIDS2017 folder> --fraction 0.10 --seeds 42 43 44 --model mlp --out results/raw` |
| `results/notebook_seed42/*` (seed-42 notebook outputs: training curves, class sizes) | `python src/build_provisional_from_notebook.py` (needs the original notebook) |
Everything above can be run in one go with `kaggle_run_all.ipynb`.

## Regenerate every table, figure and in-text number
`python src/make_tables.py --raw results/raw && python src/make_extra_figures.py --raw results/raw && cd paper && make`

| Item in the report | Produced by |
|---|---|
| Table 1 (effectiveness), Table 2 (cost) | `make_tables.py` -> `paper/generated/tab_main.tex`, `tab_cost.tex` |
| Table 3 (literature) | typed by hand from the cited abstracts (`paper/main.tex`) |
| Table 4 (per-class F1) | `make_tables.py` -> `tab_perclass.tex` |
| Tables 5, 6 (class-weight and logit-bias sensitivity) | `make_tables.py` -> `tab_webweights.tex`, `tab_webgrid.tex` |
| Table 7 (web-attack merge test) | `make_tables.py` -> `tab_merged.tex` |
| Table 8 (original-protocol replication) | `make_tables.py` -> `tab_paper.tex` |
| Fig. 1 (pipeline), Fig. 2 (class sizes), Fig. 8 (training curves) | `make_extra_figures.py` |
| Fig. 3 (trade-off), Fig. 4 (per-class F1), Fig. 5 (confusion), Fig. 7 (K sweep) | `make_tables.py` |
| Fig. 6 (LSTM vs MLP confusion, seed 42) | image copied from notebook cell 21 -> `paper/figures/notebook_confusion_lstm_vs_mlp.png` |
| Numbers inside sentences | macros in `paper/generated/numbers.tex` (written by `make_tables.py`); a few per-class values quoted in Section 4.3.1 and 4.3.2 are typed from Tables 4 and the K-sweep |

## Notes
* Seeds change the split, initialisation, dropout, batch order and tree randomness; the 50,000-per-class subsample is fixed (`DATA_SEED=42`).
* `results/notebook_seed42/` is needed by `make_extra_figures.py`; do not delete it.
* Pipeline self-test without the dataset: `python tests/make_synthetic.py /tmp/fake && python src/run_seeds.py --input-dir /tmp/fake --smoke --out /tmp/smoke`.
