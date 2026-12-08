import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

MODEL_PATH = os.getenv("MODEL_PATH", "baseline_cnn.pth")
LOG_PATH = os.getenv("LOG_PATH", os.path.join("logs", "requests.jsonl"))


class BigCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 7 * 7, 150), nn.ReLU(), nn.Linear(150, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def preprocess_and_validate(raw_image: Any) -> np.ndarray:
    """
    Validate shape (28x28), numeric float32 type, finiteness, and [0.0, 1.0] range,
    then apply training normalization (x - 0.5) / 0.5 -> [-1.0, 1.0].
    """
    try:
        arr = np.asarray(raw_image, dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Input image must be numeric 28x28 array: {exc}")

    if arr.shape != (28, 28):
        raise ValueError(f"Invalid input shape {arr.shape}; expected (28, 28).")

    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or infinite values.")

    min_val, max_val = float(arr.min()), float(arr.max())
    if min_val < 0.0 or max_val > 1.0:
        raise ValueError(
            f"Input values must be normalized to [0.0, 1.0]; got range [{min_val:.4f}, {max_val:.4f}]."
        )

    # Match training preprocessing: transforms.Normalize((0.5,), (0.5,))
    normalized = (arr - 0.5) / 0.5
    return normalized.astype(np.float32)


class PredictRequest(BaseModel):
    image: Any


class PredictResponse(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: List[float]
    latency_ms: float


model_state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = BigCNN()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location="cpu"))
    model.eval()
    model_state["model"] = model
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    yield
    model_state["model"] = None


app = FastAPI(
    title="Fashion-MNIST Inference Service",
    description="Validated PyTorch CNN serving API for Lab 10",
    version="1.0.0",
    lifespan=lifespan,
)


def log_request(arr: np.ndarray, pred_class: int, confidence: float, latency_ms: float) -> None:
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    input_hash = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "prediction": pred_class,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
        "mean_pixel": round(float(arr.mean()), 6),
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health_check():
    loaded = model_state["model"] is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True, "model_artifact": MODEL_PATH}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.perf_counter()
    try:
        arr = preprocess_and_validate(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model_state["model"](tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    log_request(arr, pred_class, confidence, latency_ms)

    return PredictResponse(
        predicted_class=pred_class,
        class_name=CLASS_NAMES[pred_class],
        confidence=round(confidence, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=round(latency_ms, 4),
    )