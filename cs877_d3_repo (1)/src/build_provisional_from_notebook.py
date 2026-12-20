#!/usr/bin/env python3
"""Encodes the seed-42 numbers that the project notebook printed (cells 19-35) into the same schema that
run_seeds.py writes, so the report can be built BEFORE the multi-seed run finishes.
Every number below is copied from a notebook cell output (cell ids in comments); nothing is invented.
Missing values are NaN. Replace with `python src/run_seeds.py` output for the final report."""
import numpy as np, pandas as pd, json, os
out = "results/notebook_seed42"; os.makedirs(out + "/confusion", exist_ok=True)
classes = ["BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS slowloris",
           "FTP-Patator", "PortScan", "SSH-Patator", "Web Attack - Brute Force", "Web Attack - XSS"]
support = [7500, 295, 7500, 1544, 7500, 825, 869, 1191, 7500, 885, 226, 98]
nan = np.nan

# ---- confusion matrix of the notebook's FINAL model (cell 35 figure; rows = actual, cols = predicted)
cm = np.array([
 [5795, 256,   93,  62,  524,  29,  31, 213,  113, 326,  11,  47],
 [  11, 284,    0,   0,    0,   0,   0,   0,    0,   0,   0,   0],
 [   8,   2, 7347,   2,  141,   0,   0,   0,    0,   0,   0,   0],
 [   0,   0,    0,1532,    1,   0,   1,   0,    0,  10,   0,   0],
 [   2,   0,   34,   0, 7453,   0,   4,   0,    0,   3,   0,   4],
 [   1,   0,    0,   4,    0, 807,  10,   0,    0,   1,   0,   2],
 [   0,   0,    0,   0,    1,  28, 838,   0,    0,   1,   0,   1],
 [   0,   0,    0,   0,    1,   0,   8,1181,    0,   1,   0,   0],
 [   2,   0,    0,   0,    3,   0,  25,   0, 7470,   0,   0,   0],
 [   4,   0,    0,   0,    1,   0,   1,   3,    3, 873,   0,   0],
 [   0,   0,    0,   0,    0,   0,   0,   0,    0,  23,  20, 183],
 [   0,   0,    0,   2,    4,   0,   0,   0,    0,   1,   0,  91]])
assert (cm.sum(1) == np.array(support)).all(), "transcription check against supports failed"
np.save(out + "/confusion/MLP-40_cw_Brute_x0.5__seed42.npy", cm)

def from_cm(cm):
    tp = np.diag(cm).astype(float); P = tp / cm.sum(0).clip(1); R = tp / cm.sum(1); F = 2*P*R/(P+R+1e-12)
    S = cm.sum(1); return P, R, F, S
P, R, F, S = from_cm(cm)
acc_f = np.trace(cm) / cm.sum(); wF = (F * S).sum() / S.sum()

row = lambda **k: k
runs = [
 # cell 19/22/23/29: LSTM  (latency: cell 22, one run on 20k test flows; params cell 14; train time cell 15)
 row(seed=42, model="LSTM-70 (cw)", n_features=70, accuracy=.88612, macro_precision=.71522, macro_recall=.84639,
     macro_f1=.74038, weighted_f1=.88772, far=1-.71, detection_rate=nan, brute_recall=.03, brute_f1=.04,
     xss_recall=.93, xss_f1=.33, val_macro_f1=nan, val_brute_recall=nan, val_xss_recall=nan, params=21836,
     size_mb=.28181, train_min=10.92246, epochs=15, lat_b512_ms=.11835, lat_b1_ms=nan),
 # cell 29/30/27: MLP on all 70 features
 row(seed=42, model="MLP-70 (cw)", n_features=70, accuracy=.9543, macro_precision=.8363, macro_recall=.8969,
     macro_f1=.8214, weighted_f1=.9550, far=nan, detection_rate=nan, brute_recall=nan, brute_f1=nan,
     xss_recall=nan, xss_f1=nan, val_macro_f1=nan, val_brute_recall=nan, val_xss_recall=nan, params=18124,
     size_mb=.23590, train_min=.42, epochs=15, lat_b512_ms=.00578, lat_b1_ms=nan),
 # cell 19/22/23/29/30/31: proposed model (40 features + class weights); per-class from cell 31
 row(seed=42, model="MLP-40 (cw)", n_features=40, accuracy=.93563, macro_precision=.78390, macro_recall=.88661,
     macro_f1=.80377, weighted_f1=.93502, far=1-.7667, detection_rate=nan, brute_recall=.0885, brute_f1=.1434,
     xss_recall=.9286, xss_f1=.4386, val_macro_f1=.8136, val_brute_recall=.1372, val_xss_recall=.9388, params=14284,
     size_mb=.19195, train_min=.42006, epochs=15, lat_b512_ms=.00596, lat_b1_ms=nan),
 # cell 26/29/30/31: ablation without class weights
 row(seed=42, model="MLP-40 (no cw)", n_features=40, accuracy=.9642, macro_precision=.8387, macro_recall=.8530,
     macro_f1=.8399, weighted_f1=.9632, far=1-.8976, detection_rate=nan, brute_recall=.8363, brute_f1=.6910,
     xss_recall=0.0, xss_f1=0.0, val_macro_f1=nan, val_brute_recall=nan, val_xss_recall=nan, params=14284,
     size_mb=.19195, train_min=.397, epochs=15, lat_b512_ms=.00553, lat_b1_ms=nan),
 # cell 32/33: final model = Brute-Force weight x0.5. Test metrics recomputed from the transcribed confusion matrix.
 row(seed=42, model="MLP-40 (cw, Brute x0.5)", n_features=40, accuracy=acc_f, macro_precision=P.mean(),
     macro_recall=R.mean(), macro_f1=F.mean(), weighted_f1=wF, far=1-R[0], detection_rate=1 - cm[1:, 0].sum()/cm[1:].sum(),
     brute_recall=R[10], brute_f1=F[10], xss_recall=R[11], xss_f1=F[11], val_macro_f1=.8151, val_brute_recall=.1372,
     val_xss_recall=.9388, params=14284, size_mb=.19195, train_min=nan, epochs=nan, lat_b512_ms=nan, lat_b1_ms=nan),
 # cell 33 (validation only; test metrics were not printed for this configuration)
 row(seed=42, model="MLP-40 (cw, Brute x0.25)", n_features=40, accuracy=nan, macro_precision=nan, macro_recall=nan,
     macro_f1=nan, weighted_f1=nan, far=nan, detection_rate=nan, brute_recall=nan, brute_f1=nan, xss_recall=nan,
     xss_f1=nan, val_macro_f1=.8143, val_brute_recall=.1327, val_xss_recall=.9388, params=14284, size_mb=nan,
     train_min=nan, epochs=nan, lat_b512_ms=nan, lat_b1_ms=nan),
]
pd.DataFrame(runs).to_csv(out + "/all_runs.csv", index=False)

pc = []
def add(model, P_, R_, F_):
    for i, c in enumerate(classes):
        pc.append(dict(seed=42, model=model, **{"class": c}, precision=P_[i], recall=R_[i], f1=F_[i], support=support[i]))
# cell 19 classification report (2 decimals only)
add("LSTM-70 (cw)", [.96,.33,.96,.86,.86,.87,.87,.78,.95,.80,.15,.20], [.71,.96,.89,.95,.96,.97,.81,1.0,.97,.99,.03,.93],
    [.81,.49,.92,.90,.91,.92,.84,.88,.96,.89,.04,.33])
# cell 31 (4 decimals): weighted == proposed, unweighted == ablation
add("MLP-40 (cw)", [.9952,.5062,.9874,.9599,.9077,.9482,.8998,.8490,.9843,.7046,.3774,.2871],
    [.7667,.9627,.9745,.9922,.9935,.9770,.9816,.9916,.9960,.9864,.0885,.9286],
    [.8661,.6636,.9809,.9758,.9486,.9624,.9389,.9148,.9901,.8220,.1434,.4386])
add("MLP-40 (no cw)", [.9576,.9447,.9959,.9858,.9648,.9682,.9554,.9842,.9838,.7350,.5888,0.0],
    [.8976,.6373,.9820,.9922,.9968,.9588,.9609,.9916,.9981,.9842,.8363,0.0],
    [.9266,.7611,.9889,.9890,.9805,.9635,.9581,.9879,.9909,.8415,.6910,0.0])
add("MLP-40 (cw, Brute x0.5)", P, R, F)
pd.DataFrame(pc).to_csv(out + "/perclass.csv", index=False)

# cell 34: top-15 rows of the logit-bias grid (validation set), brute_adj, xss_adj, acc, macroP, macroR, macroF1, brute recall, xss recall
g = [(.5,-.5,.9414,.8046,.8823,.8211,.8938,.0306),(1,0,.9410,.7961,.8819,.8173,.8938,.0306),(1,-.5,.9410,.8577,.8820,.8170,.8938,.0306),
     (0,-.5,.9394,.8235,.8951,.8153,.1372,.9388),(0,0,.9394,.8270,.8951,.8151,.1372,.9388),(-1,-.5,.9394,.8358,.8948,.8149,.1327,.9388),
     (1.5,-.5,.9406,.8556,.8818,.8149,.8938,.0306),(-.5,-.5,.9394,.8333,.8947,.8149,.1327,.9388),(1.5,.5,.9404,.7869,.8817,.8148,.8938,.0306),
     (1.5,0,.9406,.8347,.8818,.8148,.8938,.0306),(-1,0,.9394,.8357,.8947,.8147,.1327,.9388),(-.5,0,.9394,.8332,.8947,.8146,.1327,.9388),
     (0,.5,.9392,.8284,.8950,.8143,.1372,.9388),(.5,0,.9391,.8045,.8950,.8142,.1372,.9388),(-1,.5,.9392,.8352,.8947,.8140,.1327,.9388)]
pd.DataFrame([dict(seed=42, brute_adj=a, xss_adj=b, val_accuracy=c, val_macro_f1=f, val_brute_recall=h, val_xss_recall=i)
              for a,b,c,d,e,f,h,i in g]).to_csv(out + "/web_grid.csv", index=False)
json.dump(dict(classes=classes, seeds=[42], provisional=True, source="notebook408fcf2a75.ipynb outputs",
               note="grid file holds only the 15 best of 28 settings (all the notebook printed)"), open(out + "/meta.json", "w"), indent=2)
print("final-model: acc=%.4f macroF1=%.4f FAR=%.4f DR=%.5f" % (acc_f, F.mean(), 1-R[0], 1 - cm[1:, 0].sum()/cm[1:].sum()))
print("notebook printed: acc .9376 macroP .8066 macroR .8862 macroF1 .8049 -> recomputed:", round(acc_f,4), round(P.mean(),4), round(R.mean(),4), round(F.mean(),4))

# ---- training histories parsed from the notebook's Keras logs (cells 15, 17, 25, 26 -> LSTM, MLP-40 cw, MLP-40 no cw, MLP-70 cw)
import json as _j, re as _r
_nb = _j.load(open("/mnt/user-data/uploads/notebook408fcf2a75.ipynb")) if os.path.exists("/mnt/user-data/uploads/notebook408fcf2a75.ipynb") else None
if _nb:
    cells = _nb["cells"]; rows = []
    for idx, name in [(16, "LSTM-70 (cw)"), (18, "MLP-40 (cw)"), (26, "MLP-40 (no cw)"), (27, "MLP-70 (cw)")]:
        txt = "".join("".join(o.get("text", [])) for o in cells[idx]["outputs"] if o.get("output_type") == "stream")
        txt = _r.sub(r"\x1b\[[0-9;]*m", "", txt)
        for k, m in enumerate(_r.finditer(r"accuracy: ([\d.]+) - loss: ([\d.]+) - val_accuracy: ([\d.]+) - val_loss: ([\d.]+)", txt), 1):
            rows.append(dict(seed=42, model=name, epoch=k, accuracy=float(m[1]), loss=float(m[2]), val_accuracy=float(m[3]), val_loss=float(m[4])))
    pd.DataFrame(rows).to_csv(out + "/history.csv", index=False); print("history rows:", len(rows))
# ---- class counts printed in cell 4 (records encountered in the 8 files) and kept after the 50k cap
raw = {"BENIGN":2273097,"Bot":1966,"DDoS":128027,"DoS GoldenEye":10293,"DoS Hulk":231073,"DoS Slowhttptest":5499,"DoS slowloris":5796,
       "FTP-Patator":7938,"Heartbleed":11,"Infiltration":36,"PortScan":158930,"SSH-Patator":5897,"Web Attack - Brute Force":1507,
       "Web Attack - Sql Injection":21,"Web Attack - XSS":652}
pd.DataFrame([dict(label=k, raw_flows=v, kept=min(v, 50000), used_in_12class=k not in ("Heartbleed","Infiltration","Web Attack - Sql Injection"))
              for k, v in raw.items()]).to_csv(out + "/class_counts.csv", index=False)
