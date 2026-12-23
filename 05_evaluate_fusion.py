"""STEP 5: step detection and Kalman fusion on the simulated walks: Wi-Fi only vs motion only vs fused.
Run: python 05_evaluate_fusion.py     Output: results/fusion_results.csv, results/fusion_example.png"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from locator import KNNLocator
from fusion import track_walk

st = json.load(open("data/settings.json")); k = json.load(open("results/best_k.json"))["best_k"]
rm, te = pd.read_csv("data/radio_map.csv"), pd.read_csv("data/test_set.csv")
cols = [c for c in rm.columns if c.startswith("AP")]
loc = KNNLocator(k).fit(rm[cols].values, rm[["x_m", "y_m"]].values)
teA = te[te.device == "A"]
errA = np.linalg.norm(loc.predict(teA[cols].values)[0] - teA[["x_m", "y_m"]].values, axis=1)
R = np.eye(2) * (np.mean(errA ** 2) / 2)            # Wi-Fi noise per axis, measured on phone A

rows, example = [], None
for w in st["walks"]:
    df = pd.read_csv(w["file"])
    (tru, ew, ep, ef), peaks = track_walk(df, lambda v: loc.predict(v)[0][0], R, C.ASSUMED_STEP, fs=C.FS)
    rmse = lambda e: float(np.sqrt(((e - tru) ** 2).sum(axis=1).mean()))
    rows.append({"route": f"{w['from']} to {w['to']}", "length_m": w["length_m"], "steps_detected": len(peaks),
                 "steps_expected": round(w["duration_s"] * C.CADENCE), "wifi_only_rmse_m": rmse(ew),
                 "motion_only_rmse_m": rmse(ep), "fused_rmse_m": rmse(ef)})
    if w["from"] == "305": example = (tru, ew, ep, ef)
res = pd.DataFrame(rows).round(2); res.to_csv("results/fusion_results.csv", index=False)
print(f"(k = {k}; Wi-Fi mean error on phone A = {errA.mean():.1f} m)\n"); print(res.to_string(index=False))
tru, ew, ep, ef = example
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(*tru.T, "k-", lw=2, label="true path"); ax.plot(*ew.T, ".", ms=3, color="#c53030", alpha=.6, label="Wi-Fi only")
ax.plot(*ep.T, color="#d69e2e", label="motion only"); ax.plot(*ef.T, color="#2b6cb0", lw=2, label="fused (Kalman)")
ax.invert_yaxis(); ax.set_aspect("equal"); ax.legend(); ax.set_title("Route 305 to 324 (simulated walk)")
fig.tight_layout(); fig.savefig("results/fusion_example.png", dpi=130)
