"""Detectors, simplest first. All take scaled [series, time, kpi] arrays and are causal:
the score at time t uses only samples up to t."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from torch import nn


class Scaler:
    """Robust per-series scaling fitted on a calibration period."""

    def fit(self, x, per_series=True):
        axis = 1 if per_series else (0, 1)
        self.center = np.nanmedian(x, axis=axis, keepdims=True)
        mad = np.nanmedian(np.abs(x - self.center), axis=axis, keepdims=True)
        self.scale = np.maximum(1.4826 * mad, 1e-3)
        return self

    def transform(self, x):
        return np.clip((x - self.center) / self.scale, -20, 20).astype(np.float32)


def windows(x, w):
    """[S, T, K] -> read-only view [S, T, w, K]; the start is padded with the first sample."""
    padded = np.concatenate([np.repeat(x[:, :1], w - 1, axis=1), x], axis=1)
    return np.lib.stride_tricks.sliding_window_view(padded, w, axis=1).transpose(0, 1, 3, 2)


class Detector:
    """Shared batch path. Subclasses score windows [B, w, K] -> per-KPI contributions [B, K]."""

    def contributions(self, x):
        win = windows(x, self.w)
        return np.stack([self.contributions_windows(win[i]) for i in range(len(win))])

    def reduce(self, contrib):
        return contrib.sum(-1)

    def score(self, x):
        return self.reduce(self.contributions(x))

    def save(self, path, kpis, threshold):
        torch.save({"kind": type(self).__name__, "cfg": self.cfg, "params": self.params(),
                    "kpis": list(kpis), "threshold": float(threshold)}, Path(path))


class RollingZ(Detector):
    """Largest absolute deviation from calibration, averaged over a short trailing window."""

    name = "Rolling z-score"

    def __init__(self, w=15):
        self.cfg, self.w, self.tail = {"w": w}, w, w

    def fit(self, x):
        return self

    def contributions_windows(self, win):
        return np.abs(win.mean(1))

    def reduce(self, contrib):
        return contrib.max(-1)

    def params(self):
        return {}

    def restore(self, p):
        pass


class Mahalanobis(Detector):
    """Squared Mahalanobis distance of the trailing mean under a pooled, shrunk covariance.

    Unlike per-KPI z-scores it notices broken relationships, such as error rates rising
    without the usual drop in signal quality. Contributions sum exactly to the score.
    """

    name = "Mahalanobis"

    def __init__(self, w=15):
        self.cfg, self.w, self.tail = {"w": w}, w, w

    def fit(self, x):
        z = windows(x, self.w).mean(2).reshape(-1, x.shape[-1])
        self.mean = z.mean(0)
        self.precision = LedoitWolf().fit(z).precision_.astype(np.float32)
        return self

    def contributions_windows(self, win):
        d = win.mean(1) - self.mean
        return d * (d @ self.precision)

    def params(self):
        return {"mean": torch.from_numpy(self.mean), "precision": torch.from_numpy(self.precision)}

    def restore(self, p):
        self.mean, self.precision = p["mean"].numpy(), p["precision"].numpy()


class IForest:
    name = "Isolation Forest"

    def __init__(self, w=15, seed=0):
        self.w = w
        self.model = IsolationForest(n_estimators=100, max_samples=1024, random_state=seed, n_jobs=-1)

    def _features(self, x):
        win = windows(x, self.w)
        return np.concatenate([win.mean(2), win.std(2)], -1).reshape(-1, 2 * x.shape[-1])

    def fit(self, x):
        f = self._features(x)
        self.model.fit(f[:: max(1, len(f) // 50_000)])
        return self

    def contributions(self, x):
        return None  # no native per-KPI attribution

    def score(self, x):
        return -self.model.score_samples(self._features(x)).reshape(x.shape[:2])


class Autoencoder(Detector):
    """One global dense autoencoder over trailing windows, shared by every cell.

    Per-KPI score = squared mean residual over the last few steps, divided by its
    normal variance, so KPIs that are hard to reconstruct do not dominate.
    """

    name = "Autoencoder"

    def __init__(self, w=32, latent=4, hidden=128, tail=8, epochs=6, seed=0):
        self.cfg = dict(w=w, latent=latent, hidden=hidden, tail=tail, epochs=epochs, seed=seed)
        self.w, self.tail, self.epochs, self.seed = w, tail, epochs, seed

    def _build(self, k):
        c, d = self.cfg, self.w * k
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(d, c["hidden"]), nn.GELU(), nn.Linear(c["hidden"], c["latent"]),
            nn.Linear(c["latent"], c["hidden"]), nn.GELU(), nn.Linear(c["hidden"], d),
        )

    def fit(self, x, max_windows=80_000):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build(x.shape[-1])
        win = windows(x, self.w)
        n = win.shape[0] * win.shape[1]
        pick = rng.choice(n, min(n, max_windows), replace=False)
        s, t = np.unravel_index(pick, win.shape[:2])
        data = torch.from_numpy(win[s, t].reshape(len(pick), -1).copy())
        cut = max(1, len(data) // 10)
        held, train = data[:cut], data[cut:]
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(train)).split(512):
                opt.zero_grad()
                nn.functional.mse_loss(self.net(train[idx]), train[idx]).backward()
                opt.step()
        self.net.eval()
        r = self._residual(held.numpy().reshape(-1, self.w, self.k))
        self.var = np.maximum((r**2).mean(0), 1e-4)
        return self

    @torch.no_grad()
    def _residual(self, win):
        flat = torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32)).reshape(len(win), -1)
        r = (flat - self.net(flat)).reshape(len(win), self.w, self.k)
        return r[:, -self.tail :].mean(1).numpy()

    def contributions_windows(self, win):
        """Per-KPI scores for a batch of windows [B, w, K]. Used by the streaming path."""
        return self._residual(win) ** 2 / self.var

    def params(self):
        return {"k": self.k, "state": self.net.state_dict(), "var": torch.from_numpy(self.var)}

    def restore(self, p):
        self._build(p["k"])
        self.net.load_state_dict(p["state"])
        self.net.eval()
        self.var = p["var"].numpy()


def load_model(path):
    """Returns (model, kpis, threshold). Loads tensors only, never arbitrary pickles."""
    blob = torch.load(Path(path), weights_only=True)
    model = {c.__name__: c for c in (RollingZ, Mahalanobis, Autoencoder)}[blob["kind"]](**blob["cfg"])
    model.restore(blob["params"])
    return model, blob["kpis"], blob["threshold"]
