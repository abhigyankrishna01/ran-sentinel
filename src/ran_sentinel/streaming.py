"""Stateful micro-batch scoring. One ring buffer per cell, one model call per tick."""
from __future__ import annotations

import numpy as np

from .evaluate import COOLDOWN, PERSIST


class StreamingDetector:
    def __init__(self, model, kpis, threshold, calibration=240, max_missing=5):
        self.model, self.kpis, self.threshold = model, list(kpis), threshold
        self.calibration, self.max_missing = calibration, max_missing
        self.cells: dict[str, int] = {}
        k, w = len(self.kpis), model.w
        self.win = np.zeros((0, w, k), np.float32)
        self.center = np.zeros((0, k), np.float32)
        self.scale = np.ones((0, k), np.float32)
        self.last = np.full((0, k), np.nan, np.float32)
        self.missing = np.zeros(0, int)
        self.over, self.under = np.zeros(0, int), np.zeros(0, int)
        self.open, self.ready = np.zeros(0, bool), np.zeros(0, bool)
        self.warmup: dict[int, list] = {}

    def _grow(self, ids):
        new = [c for c in dict.fromkeys(ids) if c not in self.cells]
        if not new:
            return
        for c in new:
            self.cells[c] = len(self.cells)
            self.warmup[self.cells[c]] = []
        fill = {"scale": 1, "last": np.nan}
        for name in ("win", "center", "scale", "last", "missing", "over", "under", "open", "ready"):
            a = getattr(self, name)
            extra = np.full((len(new), *a.shape[1:]), fill.get(name, 0), a.dtype)
            setattr(self, name, np.concatenate([a, extra]))

    def calibrate(self, cell, history):
        """Register a cell from known history [time, kpi], skipping the live warm-up."""
        self._grow([cell])
        i, h = self.cells[cell], np.asarray(history, np.float32)
        self.center[i] = np.nanmedian(h, 0)
        self.scale[i] = np.maximum(1.4826 * np.nanmedian(np.abs(h - self.center[i]), 0), 1e-3)
        tail = np.where(np.isnan(h), self.center[i], h)[-self.model.w :]
        tail = np.concatenate([np.repeat(tail[:1], self.model.w - len(tail), 0), tail])
        self.win[i] = np.clip((tail - self.center[i]) / self.scale[i], -20, 20)
        self.last[i], self.ready[i] = tail[-1], True
        self.warmup.pop(i, None)

    def step(self, ids, values):
        """Score one sample per cell. Returns (scores, newly opened alerts).

        Scores are NaN while a cell is warming up or its telemetry is stale.
        """
        if len(set(ids)) != len(ids):
            raise ValueError("one sample per cell per step; split repeats into separate steps")
        x = np.asarray(values, np.float32).reshape(len(ids), len(self.kpis))
        self._grow(ids)
        rows = np.fromiter((self.cells[c] for c in ids), int, len(ids))
        gap = np.isnan(x)
        self.missing[rows] = np.where(gap.any(1), self.missing[rows] + 1, 0)
        x = np.where(gap, self.last[rows], x)  # carry short gaps forward
        self.last[rows] = x

        ready = self.ready[rows]
        for j in np.flatnonzero(~ready):
            buf = self.warmup[rows[j]]
            buf.append(x[j])
            if len(buf) >= self.calibration and not np.isnan(np.nanmedian(buf, 0)).any():
                self.calibrate(ids[j], np.stack(buf))

        scores = np.full(len(ids), np.nan, np.float32)
        if not ready.any():
            return scores, []
        r = rows[ready]
        z = np.clip((x[ready] - self.center[r]) / self.scale[r], -20, 20)
        shifted = np.concatenate([self.win[r, 1:], z[:, None]], 1)
        self.win[r] = shifted
        contrib = self.model.contributions_windows(shifted)
        s = self.model.reduce(contrib)
        stale = self.missing[r] > self.max_missing
        s[stale] = np.nan
        scores[ready] = s

        hot = s > self.threshold
        self.over[r] = np.where(hot, self.over[r] + 1, 0)
        self.under[r] = np.where(hot, 0, self.under[r] + 1)
        opened = ~self.open[r] & (self.over[r] >= PERSIST)
        self.open[r] = np.where(self.under[r] >= COOLDOWN, False, self.open[r] | opened)

        ready_ids = [ids[j] for j in np.flatnonzero(ready)]
        found = []
        for j in np.flatnonzero(opened):
            top = np.argsort(contrib[j])[::-1][:3]
            recent = shifted[j, -self.model.tail :].mean(0)
            found.append({
                "cell": ready_ids[j], "score": float(s[j]), "threshold": self.threshold,
                "evidence": [{"kpi": self.kpis[k], "contribution": float(contrib[j, k]),
                              "deviation": float(recent[k])} for k in top],
            })
        return scores, found
