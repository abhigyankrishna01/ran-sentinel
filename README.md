# RAN Sentinel

Streaming anomaly detection and root-cause ranking for 5G radio access network (RAN) KPIs.
It flags degrading cells, names the KPIs driving each alert, and writes a short incident note.

> **Status:** results below are on **simulated** data. A loader and benchmark for the public
> [TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS) 5G dataset are included and
> tested against its documented schema, but have not yet been run on the real files.

## Results

Simulated cells, 5 seeds, 396 labelled faults, mean ± std. Thresholds are set on fault-free
validation data for a budget of 0.2 false alerts per cell per day. 4.8% of test steps are faulty,
so a random detector scores about 0.048 PR-AUC.

| Model | PR-AUC | Fault recall | Recall, unseen cells | False alerts / cell-day | Top-1 root-cause KPI |
|---|---|---|---|---|---|
| **Rolling z-score** (default) | **0.545 ± 0.026** | 0.585 ± 0.050 | 0.525 ± 0.089 | 0.143 | 1.000 |
| Mahalanobis | 0.533 ± 0.027 | **0.598 ± 0.051** | **0.558 ± 0.072** | 0.150 | 0.974 |
| Autoencoder (PyTorch) | 0.388 ± 0.047 | 0.349 ± 0.081 | 0.329 ± 0.103 | 0.290 | 0.954 |
| Isolation Forest | 0.299 ± 0.033 | 0.200 ± 0.041 | 0.198 ± 0.110 | 0.148 | n/a |

**The simplest model wins, so it is the one that ships.** The autoencoder also overshoots the false-alert
budget. This is partly a property of the simulator: its faults are sustained shifts in individual KPIs,
which suits a z-score. Rolling z-score and Mahalanobis are within noise of each other. Real faults may rank
the models differently, which is why the TelecomTS run is the next step.

Root-cause accuracy is the share of detected faults whose top KPI is one the fault affects (2 to 5 of 8 KPIs),
so it is an easier test than naming a single true cause.

**Throughput:** 5,000 cells x 8 KPIs per tick, p99 2.7 ms on a 2-core CPU, about 1.9M cell-samples/s.
This is replayed data scored in one process. It excludes HTTP, Kafka and storage.

Raw numbers are in [`results/`](results).

## How it works

```mermaid
flowchart LR
  A[KPI samples] --> B[Per-cell robust scaling]
  B --> C[Ring buffer per cell]
  C --> D[Detector]
  D --> E[Persistence and de-duplication]
  E --> F[Top KPIs and incident note]
  F --> G[FastAPI /alerts]
```

- **One global model, per-cell scaling.** New cells calibrate from their first 240 samples; no per-cell model to maintain.
- **Same score offline and online.** A test asserts that streaming output matches batch output.
- **Missing data:** short gaps are carried forward; stale cells return no score instead of a false "healthy".
- **Grounded LLM notes (optional):** the model sees only the alert evidence. If its reply names a KPI outside that
  evidence, it is discarded for a template. This checks KPI names, not every claim.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ran-sentinel benchmark                          # trains, writes results/ and model.pt
ran-sentinel loadtest
uvicorn --factory ran_sentinel.api:create_app   # http://localhost:8000/docs
```

Run on real 5G data:

```bash
pip install -e ".[data]"
hf download AliMaatouk/TelecomTS --repo-type dataset --local-dir data/telecomts
ran-sentinel telecomts data/telecomts
```

For LLM notes, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for any OpenAI-compatible endpoint.

## Evaluation choices

- **No point-adjusted F1.** It credits a whole segment for one hit and can make random scores look strong.
- **Splits by time and by cell.** Days 1-2 train, day 3 sets thresholds, days 4-5 test; 10 of 40 cells are never trained on.
- **Hyperparameters** were chosen on separate simulator seeds (100-102), not the reported ones (0-4).
- **Hard negatives.** Unlabelled traffic surges penalise detectors that fire on unusual but healthy load.

## Limitations

- State is in memory: a restart loses it, and scaling out needs cells partitioned across workers.
- Calibration is fixed, so slow drift will raise false alerts over time.
- No authentication on the API.

## Roadmap

- [ ] Run and report TelecomTS results, including VUS-PR
- [ ] Forecast-based detector that removes the daily load cycle
- [ ] Kafka consumer keyed by cell, with checkpointed state
- [ ] Drift monitoring, scheduled recalibration and a model registry
- [ ] Grafana dashboard
