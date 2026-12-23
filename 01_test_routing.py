"""STEP 1: check the graph and test routing on many room pairs (A* vs Dijkstra).
Run: python 01_test_routing.py     Output: results/routing_tests.csv"""
import math
import pandas as pd
from graph_tools import G, route, describe_route
from config import SCALE

# ---- graph health checks ----
nodes, edges = G["nodes"], G["edges"]
adj = {k: set() for k in nodes}
for a, b, w in edges:
    adj[a].add(b); adj[b].add(a)
seen, todo = set(), ["centre"]
while todo:
    u = todo.pop()
    if u not in seen:
        seen.add(u); todo.extend(adj[u] - seen)
ratios = [w / math.hypot(nodes[a]["x"] - nodes[b]["x"], nodes[a]["y"] - nodes[b]["y"]) for a, b, w in edges]
print(f"Nodes {len(nodes)}, edges {len(edges)}, reachable from centre {len(seen)}  ->  {'connected' if len(seen) == len(nodes) else 'NOT CONNECTED'}")
print(f"Edge length / straight-line distance: min {min(ratios):.3f}, max {max(ratios):.3f} (1.0 means edges are straight lines)")
print(f"Assumed scale {SCALE} m per drawing unit\n")

# ---- routing tests ----
PAIRS = [("305", "324"), ("324", "305"), ("314", "304"), ("316", "320"), ("309", "311"), ("321", "321b"),
         ("321", "324"), ("321b", "324"), ("304", "325"), ("312", "318"), ("306", "323"), ("310", "317"),
         ("L_lab", "R_lab"), ("305", "R_lift")]
rows = []
for s, g in PAIRS:
    pa, da, ea = route(s, g, "astar"); pd_, dd, ed = route(s, g, "dijkstra")
    straight = math.hypot(nodes[s]["x"] - nodes[g]["x"], nodes[s]["y"] - nodes[g]["y"]) * SCALE
    turns = sum(1 for t in describe_route(pa) if t.startswith("Turn"))
    rows.append({"from": s, "to": g, "route_m": round(da, 1), "same_as_dijkstra": abs(da - dd) < 1e-6,
                 "straight_line_m": round(straight, 1), "detour_ratio": round(da / straight, 2), "nodes_on_path": len(pa),
                 "turns": turns, "astar_expanded": ea, "dijkstra_expanded": ed})
df = pd.DataFrame(rows); df.to_csv("results/routing_tests.csv", index=False)
print(df.to_string(index=False))
cycles = len(edges) - len(nodes) + 1
saving = 100 * (1 - df.astar_expanded.sum() / df.dijkstra_expanded.sum())
print(f"\nA* and Dijkstra agree on {df.same_as_dijkstra.sum()}/{len(df)} routes. A* expanded {saving:.0f}% fewer nodes than Dijkstra.")
print(f"Why so little difference: the floor has only {cycles} independent loops ({len(edges)} edges for {len(nodes)} nodes), so almost every "
      f"route is the only sensible path and there is little for A* to skip. A* matters more on larger or multi-floor graphs.")
print("\nSample directions, 305 to 324:")
for i, t in enumerate(describe_route(route("305", "324")[0]), 1):
    print(f"  {i}. {t}")
p, d, _ = route("305", "324", avoid_types=("stairs",))
print(f"\nStairs-free route 305 to 324: {d:.1f} m (same as normal on one floor, because stairs are dead ends)")
