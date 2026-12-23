"""Objective 1: working with the Floor 3 graph: conversion to metres, routing (A* / Dijkstra) and directions."""
import heapq
import math
import indoor_graph as ig            # the team's own graph file
from config import SCALE

G = ig.GRAPH


def nodes_m(scale=SCALE):
    """{node_id: (x, y)} in metres."""
    return {k: (v["x"] * scale, v["y"] * scale) for k, v in G["nodes"].items()}


def edges_m(scale=SCALE):
    """[(a, b, length_in_metres)]"""
    return [(a, b, w * scale) for a, b, w in G["edges"]]


def nearest_node(nodes, x, y):
    """Graph node closest to the point (x, y). `nodes` is the metre dictionary."""
    return min(nodes, key=lambda k: math.hypot(nodes[k][0] - x, nodes[k][1] - y))


def densify(nodes, edges, spacing):
    """Points every `spacing` metres along every walkable edge: the reference grid for the radio map."""
    uniq = {}
    for a, b, L in edges:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        n = max(1, int(round(L / spacing)))
        for i in range(n + 1):
            t = i / n
            x, y = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
            uniq[(round(x, 2), round(y, 2))] = (x, y)
    return list(uniq.values())


def _adjacency(avoid_types=(), keep=()):
    """Neighbour lists in metres. Nodes of an avoided type are removed (except those in `keep`)."""
    bad = {k for k, v in G["nodes"].items() if v["type"] in avoid_types and k not in keep}
    adj = {k: [] for k in G["nodes"] if k not in bad}
    for a, b, w in G["edges"]:
        if a in adj and b in adj:
            adj[a].append((b, w * SCALE)); adj[b].append((a, w * SCALE))
    return adj


def route(start, goal, avoid_types=(), algorithm="astar"):
    """Shortest path. Returns (path, length_in_metres, nodes_expanded); path is None if unreachable.
    avoid_types=("stairs",) gives a stairs-free route (no effect on one floor, where stairs are dead ends)."""
    adj = _adjacency(avoid_types, keep=(start, goal))
    nd = G["nodes"]

    def h(u):  # A* guide: straight-line distance to the goal (never longer than the real route)
        if algorithm != "astar":
            return 0.0
        return math.hypot(nd[u]["x"] - nd[goal]["x"], nd[u]["y"] - nd[goal]["y"]) * SCALE

    best, prev, heap, expanded, done = {start: 0.0}, {}, [(h(start), start)], 0, set()
    while heap:
        _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u); expanded += 1
        if u == goal:
            path = [u]
            while u in prev:
                u = prev[u]; path.append(u)
            return path[::-1], best[goal], expanded
        for v, w in adj[u]:
            nd_ = best[u] + w
            if nd_ < best.get(v, float("inf")):
                best[v], prev[v] = nd_, u
                heapq.heappush(heap, (nd_ + h(v), v))
    return None, float("inf"), expanded


def describe_route(path, turn_deg=45):
    """Plain directions. Corridors are drawn as many small segments, so small bends are ignored: a new "leg" starts only when
    the walking direction differs from the current leg's average direction by more than `turn_deg`.
    Image coordinates have y pointing DOWN, so a positive angle change is a RIGHT turn."""
    nd = G["nodes"]; steps, seen = [], []
    leg_len, leg_dx, leg_dy = 0.0, 0.0, 0.0           # current leg: length and summed direction vector

    def flush():
        nonlocal leg_len, leg_dx, leg_dy, seen
        if leg_len >= 1.0:
            extra = f" (pass: {', '.join(dict.fromkeys(seen))})" if seen else ""
            steps.append(f"Walk straight for {leg_len:.0f} m{extra}")
        leg_len, leg_dx, leg_dy, seen = 0.0, 0.0, 0.0, []

    for a, b in zip(path, path[1:]):
        dx, dy = nd[b]["x"] - nd[a]["x"], nd[b]["y"] - nd[a]["y"]
        length = math.hypot(dx, dy) * SCALE
        if leg_len > 0:
            leg_ang = math.atan2(leg_dy, leg_dx); ang = math.atan2(dy, dx)
            d = (ang - leg_ang + math.pi) % (2 * math.pi) - math.pi
            if abs(d) > math.radians(turn_deg):
                flush(); steps.append("Turn right" if d > 0 else "Turn left")
        leg_len += length; leg_dx += dx * SCALE; leg_dy += dy * SCALE
        if nd[b]["type"] == "door":                       # landmark: door/junction for a lab, lift, cooler...
            what = nd[b]["label"].replace("Door/junction for ", "")
            if not what[0].isdigit() and b != path[-1]:
                seen.append(what)
    flush()
    steps.append(f"You have arrived at {nd[path[-1]]['label']}")
    return steps
