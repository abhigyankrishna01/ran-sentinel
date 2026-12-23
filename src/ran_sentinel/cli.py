"""python -m ran_sentinel.cli {benchmark,telecomts,loadtest}"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import KPIS, STEPS_PER_DAY, load_telecomts, simulate
from .evaluate import evaluate, pick_threshold
from .models import Autoencoder, IForest, Mahalanobis, RollingZ, Scaler, load_model
from .streaming import StreamingDetector


def run_seed(seed, budget, serve=None, save=None):
    """Day 1-2 train, day 3 sets the threshold, days 4-5 test. Last 10 cells are never trained on."""
    d, D, seen = simulate(seed=seed), STEPS_PER_DAY, 30
    x = Scaler().fit(d.values[:, :D]).transform(d.values)
    test, labels = x[:, 3 * D :], d.labels[:, 3 * D :]
    faults = [replace(f, start=f.start - 3 * D, end=f.end - 3 * D) for f in d.faults]
    rows = {}
    for m in (RollingZ(), Mahalanobis(), IForest(seed=seed), Autoencoder(seed=seed)):
        m.fit(x[:seen, : 2 * D])
        thr = pick_threshold(m.score(x[:seen, 2 * D : 3 * D]), D, budget)
        score, contrib = m.score(test), m.contributions(test)
        rows[m.name] = evaluate(score, contrib, labels, faults, d.kpis, thr, D)
        new = [replace(f, series=f.series - seen) for f in faults if f.series >= seen]
        c = None if contrib is None else contrib[seen:]
        unseen = evaluate(score[seen:], c, labels[seen:], new, d.kpis, thr, D)
        rows[m.name]["event_recall_unseen_cells"] = unseen["event_recall"]
        rows[m.name]["n_faults"] = len(faults)
        if save and type(m).__name__ == serve:
            m.save(save, d.kpis, thr)
    return rows, float(labels.mean())


def benchmark(a):
    pairs = [run_seed(s, a.budget, a.serve, a.model if s == 0 else None) for s in range(a.seeds)]
    runs, prevalence = zip(*pairs)
    summary = {name: {k: {"mean": float(np.nanmean(v := [r[name][k] for r in runs])),
                          "std": float(np.nanstd(v))}
                      if not np.isnan([r[name][k] for r in runs]).all() else None
                      for k in runs[0][name]} for name in runs[0]}
    out = {"data": "simulated", "seeds": a.seeds, "false_alert_budget": a.budget,
           "fault_step_prevalence": float(np.mean(prevalence)), "summary": summary, "runs": runs}
    write(a.out, out)


def telecomts(a):
    d, groups = load_telecomts(a.root)
    rng = np.random.default_rng(0)
    ids = np.unique(groups)
    if len(ids) >= 3:  # hold out whole scenarios
        held = np.isin(groups, rng.permutation(ids)[: max(1, len(ids) // 3)])
        split = "held-out scenarios"
    else:
        held = np.arange(len(groups)) >= 0.7 * len(groups)
        split = "last 30% of chunks (fewer than 3 scenario files)"
    normal = ~d.labels.any(1)
    train = ~held & normal
    if train.sum() < 2 or not d.labels[held].any() or d.labels[held].all():
        raise SystemExit("split needs normal training chunks and a test set with both classes")
    scaler = Scaler().fit(d.values[train], per_series=False)
    x = scaler.transform(d.values)
    from sklearn.metrics import average_precision_score as ap
    y = d.labels[held].any(1)
    out = {"data": "TelecomTS", "split": split, "train_chunks": int(train.sum()),
           "test_chunks": int(held.sum()), "chunk_prevalence": float(y.mean()),
           "step_prevalence": float(d.labels[held].mean()), "models": {}}
    for m in (RollingZ(), Mahalanobis(), IForest(), Autoencoder()):
        s = m.fit(x[train]).score(x[held])
        out["models"][m.name] = {"chunk_pr_auc": float(ap(y, s.max(1))),
                                 "step_pr_auc": float(ap(d.labels[held].ravel(), s.ravel()))}
    write(a.out, out)


def loadtest(a):
    """Replay simulated telemetry through the streaming path in this process (no network)."""
    model, kpis, thr = load_model(a.model)
    det = StreamingDetector(model, kpis, thr)
    base = simulate(n_cells=20, days=2, seed=99, fault_from_day=2).values
    ids = [f"cell-{i}" for i in range(a.cells)]
    for i, c in enumerate(ids):
        det.calibrate(c, base[i % 20, :STEPS_PER_DAY])
    pick, ms = np.arange(a.cells) % 20, []
    for t in range(a.ticks + 5):
        begin = time.perf_counter()
        det.step(ids, base[pick, STEPS_PER_DAY + t])
        ms.append(1000 * (time.perf_counter() - begin))
    ms = np.array(ms[5:])
    write(a.out, {"model": type(model).__name__, "cells": a.cells, "kpis": len(KPIS), "ticks": a.ticks,
                  "cell_samples_per_sec": round(1000 * a.cells / ms.mean()),
                  "tick_ms_p50": round(float(np.percentile(ms, 50)), 2),
                  "tick_ms_p99": round(float(np.percentile(ms, 99)), 2)})


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps({k: v for k, v in obj.items() if k != "runs"}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="ran-sentinel")
    sub = p.add_subparsers(required=True)
    b = sub.add_parser("benchmark", help="compare models on simulated cells")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--budget", type=float, default=0.2, help="false alerts per cell per day")
    b.add_argument("--serve", default="RollingZ", choices=["RollingZ", "Mahalanobis", "Autoencoder"],
                   help="model to save for the API")
    b.add_argument("--model", default="model.pt")
    b.add_argument("--out", default="results/simulated.json")
    b.set_defaults(fn=benchmark)
    t = sub.add_parser("telecomts", help="benchmark on the downloaded TelecomTS dataset")
    t.add_argument("root")
    t.add_argument("--out", default="results/telecomts.json")
    t.set_defaults(fn=telecomts)
    s = sub.add_parser("loadtest", help="measure in-process streaming throughput")
    s.add_argument("--model", default="model.pt")
    s.add_argument("--cells", type=int, default=5000)
    s.add_argument("--ticks", type=int, default=500)
    s.add_argument("--out", default="results/loadtest.json")
    s.set_defaults(fn=loadtest)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
