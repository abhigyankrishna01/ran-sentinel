import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ran_sentinel.api import create_app
from ran_sentinel.cli import main
from ran_sentinel.data import KPIS, Fault, load_telecomts, simulate
from ran_sentinel.evaluate import alerts, evaluate
from ran_sentinel.explain import chat_llm, explain
from ran_sentinel.models import Autoencoder, Mahalanobis, RollingZ, Scaler, load_model
from ran_sentinel.streaming import StreamingDetector


@pytest.fixture(scope="module")
def trained():
    d = simulate(n_cells=4, days=2, seed=1, fault_from_day=1)
    x = Scaler().fit(d.values[:, :1440]).transform(d.values)
    return d, x, Autoencoder(epochs=1).fit(x[:, :1440])


def test_alerts_persist_and_merge():
    s = np.zeros(100)
    s[10] = 9  # single spike: ignored
    s[20:30] = 9
    s[35:40] = 9  # short gap: same alert
    assert alerts(s, 1) == [(22, 40)]


def test_evaluate_counts_false_alerts():
    s = np.zeros((1, 200))
    s[0, 50:60] = 9
    s[0, 150:160] = 9
    y = np.zeros((1, 200), bool)
    y[0, 48:60] = True
    m = evaluate(s, None, y, [Fault(0, 48, 60, "x", ["RSRP"])], KPIS, 1, 200)
    assert m["event_recall"] == 1 and m["false_alerts_per_cell_day"] == 1
    assert m["median_delay_steps"] == 4


def test_scores_are_causal(trained):
    _, x, m = trained
    changed = x[:1].copy()
    changed[:, 500:] += 10
    np.testing.assert_allclose(m.score(x[:1])[:, :500], m.score(changed)[:, :500], rtol=1e-4)


@pytest.mark.parametrize("kind", [RollingZ, Mahalanobis, Autoencoder])
def test_streaming_matches_batch_after_reload(trained, kind, tmp_path):
    d, x, ae = trained
    ae = ae if kind is Autoencoder else kind().fit(x[:, :1440])
    ae.save(tmp_path / "m.pt", KPIS, 1.0)
    m, _, _ = load_model(tmp_path / "m.pt")
    det = StreamingDetector(m, KPIS, threshold=1e9)
    ids = [str(i) for i in range(4)]
    for i in range(4):
        det.calibrate(ids[i], d.values[i, :1440])
    live = np.stack([det.step(ids, d.values[:, t])[0] for t in range(1440, 1540)], 1)
    np.testing.assert_allclose(live, m.score(x)[:, 1440:1540], rtol=1e-3)


def test_missing_telemetry(trained):
    d, _, m = trained
    det = StreamingDetector(m, KPIS, 1e9, max_missing=2)
    det.calibrate("a", d.values[0, :1440])
    out = [det.step(["a"], np.full((1, 8), np.nan))[0][0] for _ in range(3)]
    assert np.isfinite(out[:2]).all() and np.isnan(out[2])


def test_cold_start_and_duplicates(trained):
    d, _, m = trained
    det = StreamingDetector(m, KPIS, 1e9, calibration=40)
    s = [det.step(["new"], d.values[:1, t])[0][0] for t in range(41)]
    assert np.isnan(s[:40]).all() and np.isfinite(s[40])
    with pytest.raises(ValueError):
        det.step(["a", "a"], d.values[:2, 0])


ALERT = {"cell": "c1", "evidence": [{"kpi": "UL_SNR", "contribution": 0.8, "deviation": -4.0}]}


def test_explanation_rejects_ungrounded_llm():
    assert explain(ALERT, KPIS, lambda p: "UL_SNR fell sharply.")["source"] == "llm"
    assert explain(ALERT, KPIS, lambda p: "RSRP collapsed.")["source"] == "template_fallback"


def test_llm_client(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    reply = {"choices": [{"message": {"content": "UL_SNR fell."}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)))
    assert chat_llm("hi", client) == "UL_SNR fell."


def test_api(trained, tmp_path):
    d, _, m = trained
    m.save(tmp_path / "m.pt", KPIS, 50.0)
    c = TestClient(create_app(tmp_path / "m.pt"))

    def send(v):
        body = {"samples": [{"cell": "a", "kpis": dict(zip(KPIS, map(float, v)))}]}
        return c.post("/ingest", json=body).json()

    for t in range(240):
        send(d.values[0, t])
    bad = d.values[0, 240].copy()
    bad[1] -= 40
    for _ in range(12):
        send(bad)
    found = c.get("/alerts").json()
    assert len(found) == 1 and found[0]["evidence"][0]["kpi"] == "UL_SNR"
    assert c.post("/ingest", json={"samples": [{"cell": "a", "kpis": {"nope": 1}}]}).status_code == 422


def test_telecomts_loader_and_benchmark(tmp_path):
    rng = np.random.default_rng(0)
    for scenario in range(3):
        folder = tmp_path / str(scenario)
        folder.mkdir()
        with (folder / "chunked.jsonl").open("w") as fh:
            for i in range(10):
                bad = i % 2 == 0
                x = rng.normal(size=(2, 128))
                if bad:
                    x[0, 40:81] += 8
                fh.write(json.dumps({
                    "KPIs": {"RSRP": x[0].tolist(), "UL_SNR": x[1].tolist(), "mode": ["a"] * 128},
                    "anomalies": {"exists": bad, "type": "Jamming" if bad else None,
                                  "anomaly_duration": {"start": 40, "end": 80} if bad else None,
                                  "affected_kpis": ["RSRP"] if bad else []}}) + "\n")
    d, g = load_telecomts(tmp_path)
    assert d.kpis == ["RSRP", "UL_SNR"] and d.values.shape == (30, 128, 2)
    assert d.labels[0].sum() == 41 and len(np.unique(g)) == 3
    main(["telecomts", str(tmp_path), "--out", str(tmp_path / "r.json")])
    assert json.loads((tmp_path / "r.json").read_text())["models"]["Rolling z-score"]["chunk_pr_auc"] > 0.9
