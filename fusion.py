"""Objective 3: step detection and a Kalman filter that fuses Wi-Fi fixes with step-and-heading motion."""
import math
import numpy as np


def detect_steps(acc, fs=50, height=11.0, min_gap_s=0.3):
    """A step = a peak in the accelerometer magnitude above `height` (m/s^2), at least `min_gap_s` apart.
    Strongest peaks are kept first; weaker ones too close to a kept peak are dropped."""
    acc = np.asarray(acc, float); gap = int(min_gap_s * fs)
    cand = np.where((acc[1:-1] > acc[:-2]) & (acc[1:-1] >= acc[2:]) & (acc[1:-1] >= height))[0] + 1
    order = cand[np.argsort(-acc[cand], kind="stable")]
    blocked, kept = np.zeros(len(acc), bool), []
    for i in order:
        if not blocked[i]:
            kept.append(i); blocked[max(0, i - gap + 1): i + gap] = True
    return np.array(sorted(kept), int)


class PDRKalman:
    """State = (x, y). predict(): move one step along the compass heading. update(): pull towards a Wi-Fi fix.
    P = uncertainty, Q = motion noise added per step, R = Wi-Fi noise."""

    def __init__(self, x0, P0, Q, R):
        self.x, self.P, self.Q, self.R = np.array(x0, float), P0.copy(), Q, R

    def predict(self, step_len, heading):
        self.x = self.x + step_len * np.array([math.cos(heading), math.sin(heading)])
        self.P = self.P + self.Q

    def update(self, z):
        K = self.P @ np.linalg.inv(self.P + self.R)          # gain: how much to trust Wi-Fi vs motion
        self.x = self.x + K @ (np.asarray(z) - self.x)
        self.P = (np.eye(2) - K) @ self.P


def track_walk(df, wifi_fix, R, assumed_step, q_sigma=0.2, fs=50):
    """Runs three trackers on one simulated walk. `wifi_fix(row_values)` returns an (x, y) Wi-Fi estimate.
    Returns (true, wifi_only, motion_only, fused), one row per detected step."""
    cols = [c for c in df.columns if c.startswith("AP")]
    peaks = detect_steps(df.acc_mag.values, fs)
    fix_idx = df.index[df[cols[0]].notna()].values
    fixes = {i: wifi_fix(df.loc[i, cols].values.astype(float)) for i in fix_idx}
    first = fixes[fix_idx[0]]
    kf = PDRKalman(first, R.copy(), np.eye(2) * q_sigma ** 2, R)
    pdr, last_fix = first.copy(), first.copy()
    w, p, f, t = [], [], [], []
    for n, pk in enumerate(peaks):
        h = df.heading_meas.values[pk]
        pdr = pdr + assumed_step * np.array([math.cos(h), math.sin(h)])
        kf.predict(assumed_step, h)
        lo = peaks[n - 1] if n > 0 else -1
        for fi in fix_idx[(fix_idx > lo) & (fix_idx <= pk)]:
            kf.update(fixes[fi]); last_fix = fixes[fi]
        w.append(last_fix.copy()); p.append(pdr.copy()); f.append(kf.x.copy())
        t.append([df.true_x.values[pk], df.true_y.values[pk]])
    return tuple(np.array(a) for a in (t, w, p, f)), peaks
