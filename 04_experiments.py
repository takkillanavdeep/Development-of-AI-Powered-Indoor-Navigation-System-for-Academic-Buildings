"""STEP 4: experiments on simulated data. Change ONE setting at a time, repeat over 5 random seeds, report mean and spread.
Run: python 04_experiments.py       Output: results/experiments.csv, results/experiments.png"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from graph_tools import nodes_m, edges_m, nearest_node
from wifi_sim import RadioModel, build_radio_map, random_point_on_graph
from locator import KNNLocator, error_stats

nodes, edges = nodes_m(), edges_m()
ALL_AP = C.AP_NODES + C.AP_EXTRA                  # 15 candidate access points
xy_all = np.array([nodes[n] for n in ALL_AP])


def spread_subset(n):
    """n access points spread out as far as possible (greedy farthest-point choice). n=11 is the standard set."""
    if n >= len(ALL_AP): return list(range(len(ALL_AP)))
    if n == 11: return list(range(11))
    pick = [0]
    while len(pick) < n:
        d = [min(np.hypot(*(xy_all[i] - xy_all[j])) for j in pick) for i in range(len(ALL_AP))]
        pick.append(int(np.argmax(d)))
    return sorted(pick)


BASE = dict(n_aps=11, noise=C.NOISE_SIGMA, drift=C.DRIFT_DB, spacing=C.SPACING, scans=C.SCANS_PER_POINT, k=C.K, offset=None)


def trial(seed, n_test=300, **p):
    rng = np.random.default_rng(seed)
    model = RadioModel(xy_all, seed, noise_sigma=p["noise"])
    cols = spread_subset(p["n_aps"])
    drift = rng.normal(0, p["drift"], len(ALL_AP))
    meta, X = build_radio_map(model, nodes, edges, rng, p["spacing"], p["scans"])
    xy = np.array([[m[1], m[2]] for m in meta])
    loc = KNNLocator(p["k"]).fit(X[:, cols], xy)
    names = list(C.DEVICES); err, dev = [], []
    for i in range(n_test):
        x, y = random_point_on_graph(edges, nodes, rng)
        d = names[i % 3]; off = C.DEVICES[d] if p["offset"] is None else p["offset"]
        z = model.scan(x, y, rng, off + drift)
        est, _ = loc.predict(z[cols]); err.append(np.hypot(est[0, 0] - x, est[0, 1] - y)); dev.append(d)
    return np.array(err), np.array(dev)


EXPERIMENTS = {
    "number of access points": ("n_aps", [3, 5, 7, 11, 15]),
    "scan noise (dB)": ("noise", [1, 2, 4, 6, 8]),
    "stale-map drift (dB)": ("drift", [0, 2, 4, 6, 8]),
    "reference spacing (m)": ("spacing", [1, 2, 3, 5, 8]),
    "scans per point": ("scans", [1, 2, 5, 10]),
    "k (neighbours)": ("k", [1, 3, 5, 7, 9]),
    "phone offset (dB)": ("offset", [0, -2, -4, -6, -8]),
}
SEEDS = [1, 2, 3, 4, 5]
rows = []
for name, (key, values) in EXPERIMENTS.items():
    for v in values:
        means, meds, p90s, w5 = [], [], [], []
        for sd in SEEDS:
            e, _ = trial(sd, **{**BASE, key: v}); s = error_stats(e)
            means.append(s["mean_m"]); meds.append(s["median_m"]); p90s.append(s["p90_m"]); w5.append(s["within_5m_pct"])
        rows.append({"experiment": name, "value": v, "mean_error_m": np.mean(means), "std_across_seeds_m": np.std(means),
                     "median_m": np.mean(meds), "p90_m": np.mean(p90s), "within_5m_pct": np.mean(w5)})
        print(f"{name:26s} = {v:>4}: mean error {np.mean(means):5.2f} m (+/- {np.std(means):.2f})")
df = pd.DataFrame(rows).round(2); df.to_csv("results/experiments.csv", index=False)

fig, axes = plt.subplots(2, 4, figsize=(15, 6.5)); axes = axes.ravel()
for ax, (name, _) in zip(axes, EXPERIMENTS.items()):
    d = df[df.experiment == name]
    ax.errorbar(d.value, d.mean_error_m, yerr=d.std_across_seeds_m, marker="o", capsize=3)
    ax.set_title(name, fontsize=10); ax.set_ylabel("mean error (m)"); ax.grid(alpha=.3)
axes[-1].axis("off")
fig.suptitle("Simulated Floor 3: effect of changing one setting at a time (5 seeds, error bars = spread)")
fig.tight_layout(); fig.savefig("results/experiments.png", dpi=120)
