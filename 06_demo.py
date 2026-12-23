"""STEP 6: end-to-end demo: scan -> locate -> nearest node -> A* route -> directions.
Examples:  python 06_demo.py --at 305 --to 324
           python 06_demo.py --at R_door_lab --to 312 --phone B
Output also saved to results/demo_output.txt"""
import argparse
import numpy as np
import pandas as pd
import config as C
from graph_tools import G, nodes_m, nearest_node, route, describe_route
from wifi_sim import RadioModel, ap_positions, ap_cols
from locator import KNNLocator

ap = argparse.ArgumentParser()
ap.add_argument("--at", default="305", help="node where the user really stands")
ap.add_argument("--to", default="324", help="destination node (room number)")
ap.add_argument("--phone", default="A", choices=list(C.DEVICES))
ap.add_argument("--stairs-free", action="store_true"); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

nodes = nodes_m()
rm = pd.read_csv("data/radio_map.csv"); cols = [c for c in rm.columns if c.startswith("AP")]
loc = KNNLocator(C.K).fit(rm[cols].values, rm[["x_m", "y_m"]].values)
rng = np.random.default_rng(a.seed)
model = RadioModel(ap_positions(C.AP_NODES, nodes), C.SEED)
drift = np.random.default_rng(C.SEED).normal(0, C.DRIFT_DB, len(C.AP_NODES))     # same drift as the test data

tx, ty = nodes[a.at]
scan = model.scan(tx, ty, rng, C.DEVICES[a.phone] + drift)                         # what the phone "hears"
est = loc.predict(scan)[0][0]
start = nearest_node(nodes, *est); true_start = nearest_node(nodes, tx, ty)
avoid = ("stairs",) if a.stairs_free else ()
path, dist, _ = route(start, a.to, avoid)
lines = [f"User at {a.at} ({tx:.1f}, {ty:.1f}) m, phone {a.phone} | estimated ({est[0]:.1f}, {est[1]:.1f}) m | error {np.hypot(est[0]-tx, est[1]-ty):.1f} m",
         f"Snapped to graph node: {start} ({G['nodes'][start]['label']})" + ("   [correct]" if start == true_start else f"   [true nearest node is {true_start}]"),
         f"Route to {a.to}: {dist:.0f} m, {len(path)} nodes" + (" (stairs-free)" if a.stairs_free else ""), "Directions:"]
lines += [f"  {i}. {s}" for i, s in enumerate(describe_route(path), 1)]
print("\n".join(lines)); open("results/demo_output.txt", "w").write("\n".join(lines))
