"""STEP 2: create the simulated datasets for Floor 3.
Run: python 02_generate_data.py       Outputs in data/: radio_map.csv, test_set.csv, walk_*.csv, ap_positions.csv, settings.json
All data is SIMULATED. Label it that way on slides."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from graph_tools import G, nodes_m, edges_m, densify
from wifi_sim import RadioModel, ap_positions, build_radio_map, build_test_set, build_walk, ap_cols

rng = np.random.default_rng(C.SEED)
nodes, edges = nodes_m(), edges_m()
aps = ap_positions(C.AP_NODES, nodes); cols = ap_cols(len(aps))
model = RadioModel(aps, C.SEED)
drift = rng.normal(0, C.DRIFT_DB, len(aps))      # the stale-map effect: every AP shifts a little after the map was recorded

pd.DataFrame({"ap": cols, "node": C.AP_NODES, "x_m": [a[0] for a in aps], "y_m": [a[1] for a in aps]}).to_csv("data/ap_positions.csv", index=False)
meta, X = build_radio_map(model, nodes, edges, rng)
pd.concat([pd.DataFrame(meta, columns=["point_id", "x_m", "y_m", "nearest_node", "scan_no"]), pd.DataFrame(X, columns=cols)], axis=1).to_csv("data/radio_map.csv", index=False)
meta, X = build_test_set(model, nodes, edges, rng, drift)
pd.concat([pd.DataFrame(meta, columns=["test_id", "device", "x_m", "y_m", "nearest_node"]), pd.DataFrame(X, columns=cols)], axis=1).to_csv("data/test_set.csv", index=False)
walks = []
for s, g in C.WALK_ROUTES:
    df, length, dur = build_walk(model, nodes, rng, drift, s, g)
    f = f"data/walk_{s}_to_{g}.csv"; df.to_csv(f, index=False)
    walks.append({"file": f, "from": s, "to": g, "length_m": round(length, 1), "duration_s": round(dur, 1)})
ref = densify(nodes, edges, C.SPACING)
json.dump({"scale_m_per_unit": C.SCALE, "seed": C.SEED, "ap_nodes": C.AP_NODES, "devices": C.DEVICES, "drift_db": C.DRIFT_DB,
           "reference_points": len(ref), "scans_per_point": C.SCANS_PER_POINT, "walks": walks,
           "note": "ALL DATA IS SIMULATED. AP positions and scale are assumptions."}, open("data/settings.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(10, 8))
for a, b, _ in edges:
    ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color="#bbbbbb", lw=1)
ax.scatter(*zip(*ref), s=6, color="#2b6cb0", label=f"reference points ({len(ref)})")
for k, v in G["nodes"].items():
    if v["type"] == "room":
        ax.annotate(v["label"], nodes[k], fontsize=6, ha="center", va="center")
ax.scatter(*zip(*aps), marker="^", s=90, color="#c53030", label="assumed access points")
for c_, a in zip(cols, aps):
    ax.annotate(c_, a, fontsize=6, xytext=(4, 4), textcoords="offset points", color="#c53030")
ax.invert_yaxis(); ax.set_aspect("equal"); ax.legend(loc="lower center", fontsize=8)
ax.set_title("Floor 3: simulated reference points and assumed access points (metres)")
fig.tight_layout(); fig.savefig("results/floor_map.png", dpi=130)
print(f"radio map: {len(ref)} points x {C.SCANS_PER_POINT} scans | test set: {C.N_TEST} scans | walks: {[(w['from'], w['to'], w['length_m']) for w in walks]}")
