"""STEP 3: Wi-Fi localisation accuracy (k-NN) on the simulated data, per simulated phone.
Run: python 03_evaluate_localisation.py     Output: results/localisation_results.csv, error_vs_k.png, best_k.json"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from locator import KNNLocator, error_stats

rm, te = pd.read_csv("data/radio_map.csv"), pd.read_csv("data/test_set.csv")
cols = [c for c in rm.columns if c.startswith("AP")]
Xr, yr, Xt, yt = rm[cols].values, rm[["x_m", "y_m"]].values, te[cols].values, te[["x_m", "y_m"]].values

rows = []
for k in (1, 3, 5, 7, 9):
    pred, _ = KNNLocator(k).fit(Xr, yr).predict(Xt)
    err = np.linalg.norm(pred - yt, axis=1)
    for dev in ["All"] + sorted(te.device.unique()):
        e = err if dev == "All" else err[(te.device == dev).values]
        rows.append({"k": k, "device": dev, **error_stats(e)})
res = pd.DataFrame(rows).round(2); res.to_csv("results/localisation_results.csv", index=False)
print(res.to_string(index=False))
best = int(res[res.device == "All"].sort_values("mean_m").iloc[0]["k"])
json.dump({"best_k": best}, open("results/best_k.json", "w")); print(f"\nBest k = {best}")

fig, ax = plt.subplots(figsize=(6.5, 4))
for dev in ["All", "A", "B", "C"]:
    d = res[res.device == dev]
    ax.plot(d.k, d.mean_m, marker="o", lw=2.5 if dev == "All" else 1.2, label="all phones" if dev == "All" else f"phone {dev}")
ax.set_xlabel("k (neighbours)"); ax.set_ylabel("mean error (m)"); ax.set_title("Simulated Wi-Fi localisation error vs k"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/error_vs_k.png", dpi=130)
