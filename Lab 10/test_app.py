import json
import os
import numpy as np
import pytest
from fastapi.testclient import TestClient
from torchvision import datasets, transforms

import app as service_app
from app import app, preprocess_and_validate


# ---------------------------------------------------------
# 1. Preprocessing Unit Tests
# ---------------------------------------------------------
def test_preprocess_valid_image():
    img = np.random.rand(28, 28).astype(np.float32)
    out = preprocess_and_validate(img.tolist())
    assert out.shape == (28, 28)
    assert out.dtype == np.float32


def test_preprocess_rejects_wrong_shape():
    bad_img = np.zeros((14, 14), dtype=np.float32).tolist()
    with pytest.raises(ValueError, match="Invalid input shape"):
        preprocess_and_validate(bad_img)


def test_preprocess_rejects_out_of_range():
    unnormalized_img = (np.ones((28, 28), dtype=np.float32) * 255.0).tolist()
    with pytest.raises(ValueError, match="normalized to \\[0.0, 1.0\\]"):
        preprocess_and_validate(unnormalized_img)


def test_preprocess_rejects_nan():
    nan_img = np.zeros((28, 28), dtype=np.float32).tolist()
    nan_img[0][0] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinite"):
        preprocess_and_validate(nan_img)


# ---------------------------------------------------------
# 2. FastAPI Endpoint Tests (TestClient)
# ---------------------------------------------------------
def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True


def test_predict_valid_and_logging(tmp_path, monkeypatch):
    test_log = tmp_path / "requests.jsonl"
    monkeypatch.setattr(service_app, "LOG_PATH", str(test_log))

    valid_img = np.random.RandomState(42).rand(28, 28).astype(np.float32).tolist()
    with TestClient(app) as client:
        res = client.post("/predict", json={"image": valid_img})
        assert res.status_code == 200
        data = res.json()
        assert 0 <= data["predicted_class"] <= 9
        assert len(data["probabilities"]) == 10
        assert pytest.approx(sum(data["probabilities"]), abs=1e-4) == 1.0
        assert data["latency_ms"] > 0

    assert test_log.exists()
    logged = json.loads(test_log.read_text(encoding="utf-8").strip())
    assert logged["prediction"] == data["predicted_class"]
    assert "input_hash" in logged


def test_predict_invalid_returns_400():
    with TestClient(app) as client:
        # Wrong shape
        res_shape = client.post("/predict", json={"image": [[0.1, 0.2]]})
        assert res_shape.status_code == 400
        assert "Invalid input shape" in res_shape.json()["detail"]

        # Out of [0, 1] range
        res_range = client.post("/predict", json={"image": (np.ones((28, 28)) * 5.0).tolist()})
        assert res_range.status_code == 400
        assert "normalized" in res_range.json()["detail"]


# ---------------------------------------------------------
# 3. Regression Test on Fixed 1,000 Test Images
#    Lab 8 baseline accuracy = 0.9183 -> threshold = 0.8983
# ---------------------------------------------------------
def test_regression_accuracy_fixed_1000(tmp_path, monkeypatch):
    test_log = tmp_path / "reg_requests.jsonl"
    monkeypatch.setattr(service_app, "LOG_PATH", str(test_log))

    threshold = 0.9999  # Deliberate CI failure test (impossible 99.99% accuracy)
    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    rng = np.random.RandomState(42)
    fixed_indices = rng.choice(len(test_ds), size=1000, replace=False)

    correct = 0
    with TestClient(app) as client:
        for idx in fixed_indices:
            img_tensor, label = test_ds[int(idx)]
            img_2d = img_tensor.squeeze(0).numpy().tolist()
            res = client.post("/predict", json={"image": img_2d})
            assert res.status_code == 200
            if res.json()["predicted_class"] == int(label):
                correct += 1

    accuracy = correct / 1000.0
    print(f"\nRegression accuracy on 1,000 fixed images: {accuracy:.4f} (threshold: {threshold:.4f})")
    assert accuracy >= threshold, f"Regression failed: {accuracy:.4f} < {threshold:.4f}"