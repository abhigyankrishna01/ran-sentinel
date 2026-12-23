"""Data sources: a labelled RAN simulator and a loader for the public TelecomTS set.

Array convention everywhere: values are [series, time, kpi], labels [series, time].
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KPIS = ["RSRP", "UL_SNR", "DL_BLER", "UL_BLER", "DL_MCS", "UL_MCS", "TX_Bytes", "RX_Bytes"]
STEPS_PER_DAY = 1440  # simulator resolution: one sample per minute

# KPI -> signed shift, in units of that KPI's noise, at full severity.
FAULTS = {
    "interference": {"UL_SNR": -5, "DL_BLER": 4, "UL_BLER": 5, "DL_MCS": -3, "UL_MCS": -4},
    "antenna_degradation": {"RSRP": -5, "UL_SNR": -3, "DL_MCS": -3},
    "backhaul_congestion": {"TX_Bytes": -4, "RX_Bytes": -4},
}


@dataclass
class Fault:
    series: int
    start: int
    end: int  # exclusive
    kind: str
    kpis: list[str] = field(default_factory=list)


@dataclass
class Dataset:
    values: np.ndarray
    labels: np.ndarray
    faults: list[Fault]
    kpis: list[str]


def simulate(n_cells=40, days=5, seed=0, fault_from_day=3, faults_per_cell_day=1.0) -> Dataset:
    """Simulate cells with daily load, autocorrelated radio noise and labelled faults.

    Unlabelled traffic surges are included as hard negatives: they look unusual
    but are normal behaviour, so a detector that fires on them is penalised.
    """
    rng = np.random.default_rng(seed)
    T, K = days * STEPS_PER_DAY, len(KPIS)
    t = np.arange(T)

    noise = np.empty((n_cells, T, K))
    shocks = rng.normal(size=(n_cells, T, K))
    rho = 0.8
    noise[:, 0] = shocks[:, 0]
    for i in range(1, T):
        noise[:, i] = rho * noise[:, i - 1] + np.sqrt(1 - rho**2) * shocks[:, i]

    phase = rng.uniform(-0.6, 0.6, (n_cells, 1))
    load = 0.5 + 0.4 * np.sin(2 * np.pi * t / STEPS_PER_DAY + phase - np.pi / 2)
    for c in range(n_cells):
        for _ in range(rng.poisson(1.0 * days)):
            s, d = rng.integers(0, T - 60), rng.integers(15, 60)
            load[c, s : s + d] += rng.uniform(0.3, 0.6)

    ix = {k: i for i, k in enumerate(KPIS)}
    z = noise.copy()
    snr = z[..., ix["UL_SNR"]]
    # Physical coupling: better SNR lowers block errors and raises the coding scheme.
    for name, w in [("DL_BLER", -0.6), ("UL_BLER", -0.7), ("DL_MCS", 0.7), ("UL_MCS", 0.75)]:
        z[..., ix[name]] = w * snr + np.sqrt(1 - w**2) * noise[..., ix[name]]

    labels = np.zeros((n_cells, T), bool)
    faults: list[Fault] = []
    first = fault_from_day * STEPS_PER_DAY
    for c in range(n_cells):
        for _ in range(rng.poisson(faults_per_cell_day * (days - fault_from_day))):
            d = int(rng.integers(20, 120))
            s = int(rng.integers(first, T - d))
            if labels[c, max(0, s - 60) : s + d + 60].any():
                continue
            kind = str(rng.choice(list(FAULTS)))
            severity = rng.uniform(0.3, 1.0)
            ramp = np.minimum(1, np.arange(1, d + 1) / rng.integers(1, 20))
            for k, shift in FAULTS[kind].items():
                z[c, s : s + d, ix[k]] += severity * shift * ramp
            labels[c, s : s + d] = True
            faults.append(Fault(c, s, s + d, kind, list(FAULTS[kind])))

    base = np.array([-85, 18, 8, 8, 18, 16, 14, 12.0])  # traffic is log-bytes
    spread = np.array([6, 3, 1.5, 1.5, 2, 2, 0.8, 0.8])
    unit = np.array([2, 1.5, 1.2, 1.2, 1.5, 1.5, 0.25, 0.25])
    offset = base + spread * rng.normal(size=(n_cells, 1, K))
    x = offset + unit * z
    for k in ("TX_Bytes", "RX_Bytes"):
        x[..., ix[k]] += 2.0 * load
    for k in ("DL_BLER", "UL_BLER"):
        x[..., ix[k]] = np.clip(x[..., ix[k]], 0, 100)
    return Dataset(x.astype(np.float32), labels, faults, KPIS)


def load_telecomts(root: str | Path) -> tuple[Dataset, np.ndarray]:
    """Read TelecomTS ``chunked.jsonl`` files. Returns (dataset, scenario id per chunk).

    Each 128-step chunk becomes one series. Non-numeric KPIs are dropped. The scenario
    id is the file a chunk came from, so callers can split without leaking a scenario.
    """
    files = sorted(Path(root).rglob("chunked.jsonl"))
    if not files:
        raise FileNotFoundError(f"no chunked.jsonl under {root}")
    rows, groups = [], []
    for g, path in enumerate(files):
        with path.open() as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    rows.append({"KPIs": row["KPIs"], "anomalies": row["anomalies"]})
                    groups.append(g)

    def numeric(v):
        try:
            return np.asarray(v, dtype=np.float32)
        except (TypeError, ValueError):
            return None

    names = [k for k in rows[0]["KPIs"] if all(numeric(r["KPIs"].get(k)) is not None for r in rows)]
    names = [k for k in names if numeric(rows[0]["KPIs"][k]).ndim == 1]
    values = np.stack([np.stack([numeric(r["KPIs"][k]) for k in names], -1) for r in rows])
    labels = np.zeros(values.shape[:2], bool)
    faults = []
    for i, r in enumerate(rows):
        a = r["anomalies"]
        if a.get("exists"):
            dur = a["anomaly_duration"]
            s, e = int(dur["start"]), int(dur["end"]) + 1  # source end is inclusive
            labels[i, s:e] = True
            faults.append(Fault(i, s, e, a["type"], list(a.get("affected_kpis") or [])))
    return Dataset(values, labels, faults, names), np.asarray(groups)
