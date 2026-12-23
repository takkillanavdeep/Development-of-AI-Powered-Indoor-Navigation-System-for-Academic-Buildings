"""Self-test: confirms every part behaves correctly. Run: python check_everything.py"""
import math, numpy as np
import indoor_graph as ig
import config as C
from graph_tools import route, describe_route, nodes_m, edges_m
from locator import KNNLocator
from fusion import detect_steps, PDRKalman
from wifi_sim import RadioModel, ap_positions, build_radio_map

results = []
def check(name, ok, detail=""):
    results.append(ok); print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

# routing: our A* agrees with the team's own indoor_graph.py, and with Dijkstra
agree = all(abs(route(s, g)[1] / C.SCALE - ig.astar(s, g)[1]) < 0.5 and abs(route(s, g)[1] - route(s, g, algorithm="dijkstra")[1]) < 1e-9
            for s, g in [("305", "324"), ("314", "304"), ("316", "320"), ("321", "321b"), ("L_lab", "R_lab")])
check("A* = Dijkstra = indoor_graph.py", agree)
check("Directions end with arrival", describe_route(route("305", "324")[0])[-1].startswith("You have arrived"))
# turn direction: heading east then south in image coordinates must be a RIGHT turn
import graph_tools as gt
gt.G["nodes"]["_t1"] = {"x": 0, "y": 0, "type": "junction", "label": "t1"}; gt.G["nodes"]["_t2"] = {"x": 100, "y": 0, "type": "junction", "label": "t2"}
gt.G["nodes"]["_t3"] = {"x": 100, "y": 100, "type": "junction", "label": "t3"}
check("East then south = Turn right", "Turn right" in describe_route(["_t1", "_t2", "_t3"]))
for k in ("_t1", "_t2", "_t3"): del gt.G["nodes"][k]
# k-NN: a scan taken exactly at a stored point returns that point
rng = np.random.default_rng(0); nodes, edges = nodes_m(), edges_m()
model = RadioModel(ap_positions(C.AP_NODES, nodes), 1, noise_sigma=0.0)
meta, X = build_radio_map(model, nodes, edges, rng, 2.0, 1); xy = np.array([[m[1], m[2]] for m in meta])
est = KNNLocator(3).fit(X, xy).predict(X[:50])[0]
check("k-NN returns the stored position for a stored scan", np.allclose(est, xy[:50], atol=0.01))
try:
    from sklearn.neighbors import KNeighborsRegressor
    Xn = X + np.random.default_rng(1).normal(0, 3, X.shape)
    ours = KNNLocator(5).fit(X, xy).predict(Xn[:100])[0]
    ref = KNeighborsRegressor(5, weights="distance").fit(X, xy).predict(Xn[:100])
    check("Own k-NN = scikit-learn k-NN", np.allclose(ours, ref, atol=1e-6))
except ImportError:
    print("[SKIP] scikit-learn not installed")
# zones: two floors with different signals are separated
Xz = np.vstack([X, X - 20]); xyz = np.vstack([xy, xy]); zz = np.array([0] * len(X) + [1] * len(X))
pos, zone = KNNLocator(3).fit(Xz, xyz, zz).predict(np.vstack([X[:20], X[:20] - 20]))
check("Floor vote picks the right floor", (zone == np.array([0] * 20 + [1] * 20)).all())
# steps: 10 s at 1.8 steps/s should give about 18 steps
t = np.arange(0, 10, 1 / 50); acc = 9.81 + 3 * np.cos(2 * np.pi * 1.8 * t) + np.random.default_rng(2).normal(0, 0.4, t.size)
n = len(detect_steps(acc)); check("Step detector counts about 18 steps", 16 <= n <= 19, f"(counted {n})")
try:
    from scipy.signal import find_peaks
    check("Own step detector = scipy find_peaks", np.array_equal(detect_steps(acc), find_peaks(acc, height=11.0, distance=15)[0]))
except ImportError:
    print("[SKIP] scipy not installed")
# Kalman: a precise Wi-Fi fix pulls a drifting estimate back
kf = PDRKalman([0, 0], np.eye(2) * 9, np.eye(2) * 0.04, np.eye(2) * 4)
for _ in range(10): kf.predict(0.7, 0.0)
before = abs(kf.x[0] - 7.0); kf.update([7.0, 0.0]); check("Kalman update moves towards the fix", abs(kf.x[0] - 7.0) <= before)
print(f"\n{sum(results)}/{len(results)} checks passed")
