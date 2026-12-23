"""Alert -> short incident note. An LLM is optional and never trusted blindly: a reply that
names a KPI outside the evidence is discarded in favour of the template."""
from __future__ import annotations

import json
import os
import re

import httpx

PROMPT = (
    "Write a two-sentence incident note for a network operations engineer. Use only the JSON "
    "evidence. Deviation is in robust standard deviations from the cell's own baseline. "
    "Do not claim a confirmed cause.\n"
)


def template(alert):
    parts = [f"{e['kpi']} {'above' if e['deviation'] > 0 else 'below'} baseline by "
             f"{abs(e['deviation']):.1f} sd" for e in alert["evidence"]]
    return f"Cell {alert['cell']}: anomalous KPI pattern. Leading evidence: {'; '.join(parts)}."


def chat_llm(prompt, client=None):
    """Call any OpenAI-compatible endpoint set by LLM_BASE_URL, LLM_API_KEY and LLM_MODEL."""
    client = client or httpx.Client(timeout=10)
    r = client.post(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}"},
        json={"model": os.environ["LLM_MODEL"], "messages": [{"role": "user", "content": prompt}]},
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def explain(alert, kpis, llm=None):
    if llm is None and os.environ.get("LLM_BASE_URL"):
        llm = chat_llm
    if llm is None:
        return {"text": template(alert), "source": "template"}
    try:
        text = llm(PROMPT + json.dumps(alert))
    except (httpx.HTTPError, KeyError, ValueError):
        return {"text": template(alert), "source": "template_fallback"}
    allowed = {e["kpi"] for e in alert["evidence"]}
    named = {k for k in kpis if re.search(rf"\b{re.escape(k)}\b", text, re.I)}
    if not text or not named or not named <= allowed:
        return {"text": template(alert), "source": "template_fallback"}
    return {"text": text, "source": "llm"}
