"""Create a tiny fake CICIDS2017-like folder (same quirks: padded headers, inf/NaN, odd label bytes)
so that src/run_seeds.py can be smoke-tested without the real 1 GB dataset."""
import sys, os, numpy as np, pandas as pd
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
classes = {"BENIGN": 3000, "DDoS": 1200, "DoS Hulk": 1500, "PortScan": 1000, "Bot": 400, "FTP-Patator": 500,
           "SSH-Patator": 450, "DoS GoldenEye": 600, "Web Attack \ufffd Brute Force": 380, "Web Attack \ufffd XSS": 200,
           "DoS slowloris": 350, "DoS Slowhttptest": 330, "Infiltration": 36, "Heartbleed": 11}
nf = 78
cols = [f" feat_{i}" for i in range(nf)]
frames = []
for ci, (c, n) in enumerate(classes.items()):
    centre = rng.normal(0, 1, nf) * (0.0 if c == "BENIGN" else 1.0)
    if "XSS" in c:  # make the two web-attack classes nearly indistinguishable, as in the real data
        centre = frames[-1].iloc[:, :nf].mean().values + rng.normal(0, 0.05, nf)
    d = pd.DataFrame(rng.normal(centre, 1.5, (n, nf)), columns=cols)
    d.iloc[:, 5] = 0.0                      # a constant column
    d[" Label"] = c
    frames.append(d)
df = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.iloc[::97, 3] = np.inf; df.iloc[::53, 7] = np.nan
half = len(df) // 2
df.iloc[:half].to_csv(os.path.join(out, "Monday.csv"), index=False)
df.iloc[half:].to_csv(os.path.join(out, "Tuesday.csv"), index=False)
print("wrote", out, len(df), "rows")
