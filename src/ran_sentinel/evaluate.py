"""Operational metrics. Point-adjusted F1 is deliberately absent: it credits a whole
segment for one hit and can make random scores look excellent."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

PERSIST, COOLDOWN = 3, 15  # samples above threshold to open, below it to close


def alerts(score, threshold, persist=PERSIST, cooldown=COOLDOWN):
    """Turn one score series into de-duplicated alerts [(open, close)]."""
    out, over, under, start = [], 0, 0, None
    for t, hot in enumerate(np.asarray(score) > threshold):
        over, under = (over + 1, 0) if hot else (0, under + 1)
        if start is None and over >= persist:
            start = t
        elif start is not None and under >= cooldown:
            out.append((start, t - cooldown + 1))
            start = None
    if start is not None:
        out.append((start, len(score)))
    return out


def pick_threshold(score, steps_per_day, target_per_day):
    """Lowest threshold whose alert rate on fault-free data meets the budget."""
    days = score.size / steps_per_day
    for q in 1 - np.geomspace(0.05, 1e-6, 60):
        thr = float(np.quantile(score, q))
        if sum(len(alerts(s, thr)) for s in score) / days <= target_per_day:
            return thr
    return float(score.max())


def evaluate(score, contrib, labels, faults, kpis, threshold, steps_per_day, tolerance=15):
    """Faults must use the same series and time indexing as ``score``."""
    raised = [alerts(s, threshold) for s in score]
    matched, delays, top1, false = 0, [], [], 0
    for f in faults:
        hits = [a for a in raised[f.series] if a[0] < f.end and a[1] > f.start]
        if hits:
            matched += 1
            at = max(hits[0][0], f.start)
            delays.append(at - f.start)
            if contrib is not None:
                top1.append(kpis[int(contrib[f.series, at].argmax())] in f.kpis)
    for i, series in enumerate(raised):
        spans = [(f.start, f.end + tolerance) for f in faults if f.series == i]
        false += sum(not any(a < e and b > s for s, e in spans) for a, b in series)
    return {
        "pr_auc": float(average_precision_score(labels.ravel(), score.ravel())),
        "event_recall": matched / len(faults) if faults else float("nan"),
        "false_alerts_per_cell_day": false / (score.size / steps_per_day),
        "median_delay_steps": float(np.median(delays)) if delays else float("nan"),
        "root_cause_top1": float(np.mean(top1)) if top1 else float("nan"),
    }
