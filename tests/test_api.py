from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def client():
    if not (ROOT / "models" / "model.joblib").exists():
        from src.train import main
        main()
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_model_quality(client):
    m = client.get("/model-info").json()["test_metrics"]
    assert m["average_precision"] > 0.95
    assert m["precision_spam"] > 0.95


@pytest.mark.parametrize("text", [
    "URGENT! You have won a 1 week FREE membership in our £100,000 prize Jackpot! Txt CLAIM to 81010",
    "Congratulations! You've been selected for a free cash prize. Call 09061701461 now",
])
def test_obvious_spam(client, text):
    r = client.post("/predict", json={"text": text}).json()
    assert r["label"] == "spam"
    assert r["top_spam_tokens"], "spam prediction should come with explanations"


@pytest.mark.parametrize("text", [
    "Hey, are we still meeting for lunch tomorrow at 1?",
    "Ok I'll call you when I get home",
])
def test_obvious_ham(client, text):
    assert client.post("/predict", json={"text": text}).json()["label"] == "ham"


def test_batch(client):
    r = client.post("/predict/batch", json={"messages": [{"text": "hi"}, {"text": "FREE prize call now"}]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_empty_text_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422
