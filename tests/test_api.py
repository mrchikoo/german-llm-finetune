import pytest
from fastapi.testclient import TestClient

from src.common import ROOT


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ.pop("CLASSIFIER_BACKEND", None)
    p = ROOT / "models/tfidf_lr.joblib"
    if not p.exists():
        from src.baseline_tfidf import main
        main()
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "backend": "tfidf", "requested_backend": "tfidf", "model_loaded": True, "detail": None}


def test_classify_schema(client):
    r = client.post("/classify", json={"text": "Guten Tag, ich kann mich nicht mehr in mein Konto einloggen. Das ist sehr dringend!"})
    assert r.status_code == 200
    j = r.json()
    assert j["kategorie"] in {"Rechnung", "Technik", "Lieferung", "Retoure", "Vertrag", "Konto", "Produktberatung"}
    assert j["dringlichkeit"] in {"niedrig", "mittel", "hoch"}
    assert j["summary_method"] == "extractive" and j["backend"] == "tfidf" and j["fallback_used"] is False
    assert j["zusammenfassung"]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "kurz"}, {"text": "x" * 5001}, {"text": 123}])
def test_validation_errors(client, payload):
    assert client.post("/classify", json=payload).status_code == 422


def test_unavailable_llm_backend_falls_back(monkeypatch):
    monkeypatch.setenv("CLASSIFIER_BACKEND", "hf")
    monkeypatch.setenv("MODEL_ID", "does/not-exist-locally")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from app.main import app
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and h["backend"] == "tfidf" and h["detail"]
        r = c.post("/classify", json={"text": "Meine Rechnung enthält einen falschen Betrag, bitte prüfen."}).json()
        assert r["fallback_used"] is True and r["backend"] == "tfidf"


def test_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "Classify" in r.text
