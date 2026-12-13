"""FastAPI service for the SMS spam classifier.

Run locally:   uvicorn app.main:app --reload
Docs:          http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.model import explain

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "model.joblib"))
API_VERSION = "1.0.0"
_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    _state["bundle"] = joblib.load(MODEL_PATH)
    yield
    _state.clear()


app = FastAPI(
    title="SMS Spam Classifier API",
    description="Flags SMS messages as spam or ham and shows which words drove the decision.",
    version=API_VERSION,
    lifespan=lifespan,
)


class Message(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, examples=[
        "WINNER!! You have won a £1000 prize. Call 09061701461 to claim now"])


class Prediction(BaseModel):
    label: str
    spam_probability: float
    top_spam_tokens: list[dict]


class Batch(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=500)


def _predict(texts: list[str]) -> list[Prediction]:
    b = _state["bundle"]
    probs = b["pipeline"].predict_proba(texts)[:, 1]
    return [
        Prediction(
            label="spam" if p >= b["threshold"] else "ham",
            spam_probability=round(float(p), 4),
            top_spam_tokens=explain(b["pipeline"], t, b["weights"], b["feature_names"]),
        )
        for t, p in zip(texts, probs)
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "bundle" in _state, "version": API_VERSION}


@app.get("/model-info")
def model_info() -> dict:
    b = _state["bundle"]
    return {"model": b["model_name"], "threshold": b["threshold"], "test_metrics": b["test_metrics"]}


@app.post("/predict", response_model=Prediction)
def predict(msg: Message) -> Prediction:
    return _predict([msg.text])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch) -> list[Prediction]:
    return _predict([m.text for m in batch.messages])
