"""Objective 2: k-nearest-neighbours Wi-Fi fingerprint locator, written with plain NumPy."""
import numpy as np


def error_stats(err):
    """Summary of position errors (metres)."""
    err = np.asarray(err, float)
    return {"n": len(err), "mean_m": err.mean(), "median_m": float(np.median(err)), "p90_m": float(np.percentile(err, 90)),
            "within_3m_pct": 100 * float((err <= 3).mean()), "within_5m_pct": 100 * float((err <= 5).mean()),
            "within_10m_pct": 100 * float((err <= 10).mean())}


def _knn(Q, R, k):
    """For each query row in Q: indices and distances of its k nearest rows in R (Euclidean distance in signal space)."""
    out_i, out_d = [], []
    r2 = (R ** 2).sum(1)
    for s in range(0, len(Q), 256):                         # batches keep memory small
        q = Q[s:s + 256]
        d2 = (q ** 2).sum(1)[:, None] + r2[None, :] - 2 * q @ R.T
        d = np.sqrt(np.maximum(d2, 0))
        kk = min(k, R.shape[0])
        idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        dd = np.take_along_axis(d, idx, 1)
        o = np.argsort(dd, axis=1)
        out_i.append(np.take_along_axis(idx, o, 1)); out_d.append(np.take_along_axis(dd, o, 1))
    return np.vstack(out_i), np.vstack(out_d)


def _weights(d):
    """Closer neighbours count more (1/distance). An exact match takes all the weight."""
    w = 1.0 / np.maximum(d, 1e-12)
    exact = d == 0
    if exact.any():
        rows = exact.any(axis=1)
        w[rows] = exact[rows].astype(float)
    return w


class KNNLocator:
    """fit(X, xy, zone): X = signal matrix, xy = known positions, zone = floor (or building+floor), optional.
    predict(Q) returns (positions, zones)."""

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, xy, zone=None):
        self.X, self.xy = np.asarray(X, float), np.asarray(xy, float)
        self.zone = None if zone is None else np.asarray(zone)
        if self.zone is not None:
            self.rows = {z: np.where(self.zone == z)[0] for z in np.unique(self.zone)}
        return self

    def predict(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        if self.zone is None:                               # single floor: average the k nearest positions
            i, d = _knn(Q, self.X, self.k); w = _weights(d)
            return (self.xy[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True), None
        i, d = _knn(Q, self.X, self.k); w = _weights(d)     # step 1: vote for the zone (floor)
        zones = []
        for row in range(len(Q)):
            score = {}
            for z, wt in zip(self.zone[i[row]], w[row]):
                score[z] = score.get(z, 0) + wt
            zones.append(max(score, key=score.get))
        zones = np.array(zones); pos = np.zeros((len(Q), 2))
        for z in np.unique(zones):                          # step 2: k nearest inside that zone only
            q = np.where(zones == z)[0]; rows = self.rows[z]
            ii, dd = _knn(Q[q], self.X[rows], self.k); ww = _weights(dd)
            pos[q] = (self.xy[rows][ii] * ww[..., None]).sum(1) / ww.sum(1, keepdims=True)
        return pos, zones
