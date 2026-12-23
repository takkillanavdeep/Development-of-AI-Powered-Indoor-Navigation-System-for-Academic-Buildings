"""Simulated Wi-Fi fingerprints and walking traces on the Floor 3 graph (replaces walking the building)."""
import math
import numpy as np
import pandas as pd
import config as C
from graph_tools import nodes_m, edges_m, nearest_node, densify, route


class RadioModel:
    """RSSI = P0 - 10*n*log10(distance) + smooth shadowing + scan noise (+ phone offset)."""

    def __init__(self, ap_xy, seed, noise_sigma=C.NOISE_SIGMA, shadow_sigma=C.SHADOW_SIGMA):
        self.ap = np.array(ap_xy, float)
        self.noise, self.shadow_sigma = noise_sigma, shadow_sigma
        th, lam, ph = [], [], []
        for i in range(len(self.ap)):                       # each AP gets its own smooth "wall pattern"
            r = np.random.default_rng(seed + 1000 + i)
            th.append(r.uniform(0, 2 * np.pi, 8)); lam.append(r.uniform(8, 30, 8)); ph.append(r.uniform(0, 2 * np.pi, 8))
        self.th, self.lam, self.ph = np.array(th), np.array(lam), np.array(ph)

    def mean_rssi(self, x, y):
        d = np.maximum(1.0, np.hypot(x - self.ap[:, 0], y - self.ap[:, 1]))
        waves = np.cos(2 * np.pi * (x * np.cos(self.th) + y * np.sin(self.th)) / self.lam + self.ph)
        shadow = self.shadow_sigma * math.sqrt(2 / self.th.shape[1]) * waves.sum(axis=1)
        return C.P0 - 10 * C.PATH_LOSS_N * np.log10(d) + shadow

    def scan(self, x, y, rng, offset=0.0):
        """One phone reading at (x, y). `offset` is the phone offset and/or per-AP drift (dB)."""
        r = self.mean_rssi(x, y) + offset + rng.normal(0, self.noise, len(self.ap))
        return np.where(r > C.DETECTION_LIMIT, r, C.NOT_DETECTED)


def ap_positions(names, nodes):
    return [nodes[n] for n in names]


def random_point_on_graph(edges, nodes, rng):
    L = np.array([e[2] for e in edges]); L = L / L.sum()
    a, b, _ = edges[rng.choice(len(edges), p=L)]
    t = rng.uniform(); (x1, y1), (x2, y2) = nodes[a], nodes[b]
    return x1 + (x2 - x1) * t, y1 + (y2 - y1) * t


def build_radio_map(model, nodes, edges, rng, spacing=C.SPACING, scans=C.SCANS_PER_POINT):
    """Returns (meta rows, X): meta = [point_id, x, y, nearest_node, scan_no]; X = signal matrix."""
    meta, X = [], []
    for pid, (x, y) in enumerate(densify(nodes, edges, spacing)):
        nn = nearest_node(nodes, x, y)
        for s in range(scans):
            meta.append([pid, round(x, 2), round(y, 2), nn, s]); X.append(np.round(model.scan(x, y, rng, 0.0), 1))
    return meta, np.array(X)


def build_test_set(model, nodes, edges, rng, drift, n_test=C.N_TEST, devices=C.DEVICES):
    """Scans at random points NOT in the radio map, rotating through the phones."""
    names, meta, X = list(devices), [], []
    for i in range(n_test):
        x, y = random_point_on_graph(edges, nodes, rng)
        d = names[i % len(names)]
        meta.append([i, d, round(x, 2), round(y, 2), nearest_node(nodes, x, y)])
        X.append(np.round(model.scan(x, y, rng, devices[d] + drift), 1))
    return meta, np.array(X)


def build_walk(model, nodes, rng, drift, start, goal):
    """Simulated walk along the A* route: accelerometer, noisy compass heading, Wi-Fi scan every 2 s, true position."""
    path, _, _ = route(start, goal)
    P = np.array([nodes[n] for n in path])
    seg = np.hypot(*np.diff(P, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)]); total = cum[-1]
    step_len = rng.normal(C.TRUE_STEP, 0.04, int(total / C.TRUE_STEP) + 20)
    step_pos = np.cumsum(step_len); step_t = np.arange(1, len(step_pos) + 1) / C.CADENCE
    keep = step_pos <= total
    step_pos, step_t = np.concatenate([[0], step_pos[keep]]), np.concatenate([[0], step_t[keep]])
    T = step_t[-1]; t = np.arange(0, T, 1 / C.FS)
    s = np.interp(t, step_t, step_pos)
    x, y = np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])
    seg_i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    head = np.arctan2(*(np.diff(P, axis=0)[seg_i][:, ::-1].T))
    head_meas = (head + rng.normal(0, 0.05)
                 + np.cumsum(rng.normal(0, 0.01 * math.sqrt(1 / C.FS), len(t)))
                 + rng.normal(0, 0.05, len(t)))
    acc = 9.81 + 3.0 * np.cos(2 * np.pi * C.CADENCE * t) + rng.normal(0, 0.4, len(t))
    df = pd.DataFrame({"t": np.round(t, 3), "acc_mag": np.round(acc, 3), "heading_meas": np.round(head_meas, 4),
                       "true_x": np.round(x, 3), "true_y": np.round(y, 3)})
    wifi = np.full((len(t), len(model.ap)), np.nan)
    for i in range(0, len(t), 2 * C.FS):
        wifi[i] = np.round(model.scan(x[i], y[i], rng, drift), 1)
    for j in range(len(model.ap)):
        df[f"AP{j + 1:02d}"] = wifi[:, j]
    return df, float(total), float(T)


def ap_cols(n):
    return [f"AP{i + 1:02d}" for i in range(n)]
