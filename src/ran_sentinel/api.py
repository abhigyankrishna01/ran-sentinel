"""HTTP service. State is in memory, so run one worker per partition of cells."""
from __future__ import annotations

import os
import threading
from collections import deque

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .explain import explain
from .models import load_model
from .streaming import StreamingDetector


class Sample(BaseModel):
    cell: str
    kpis: dict[str, float | None]


class Batch(BaseModel):
    samples: list[Sample] = Field(min_length=1, max_length=10_000)


def create_app(model_path=None):
    model, kpis, threshold = load_model(model_path or os.environ.get("MODEL_PATH", "model.pt"))
    detector = StreamingDetector(model, kpis, threshold)
    recent: deque = deque(maxlen=1000)
    lock = threading.Lock()
    app = FastAPI(title="RAN Sentinel")

    @app.get("/health")
    def health():
        return {"status": "ok", "cells": len(detector.cells), "kpis": kpis}

    @app.post("/ingest")
    def ingest(batch: Batch):
        for s in batch.samples:
            if unknown := set(s.kpis) - set(kpis):
                raise HTTPException(422, f"unknown KPIs: {sorted(unknown)}")
        nan = float("nan")
        rows = [[nan if (v := s.kpis.get(k)) is None else v for k in kpis] for s in batch.samples]
        try:
            with lock:
                scores, found = detector.step([s.cell for s in batch.samples], rows)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        for a in found:
            a["note"] = explain(a, kpis)
            recent.appendleft(a)
        return {"scores": {s.cell: None if v != v else float(v)
                           for s, v in zip(batch.samples, scores)}, "alerts": found}

    @app.get("/alerts")
    def list_alerts():
        return list(recent)

    return app
