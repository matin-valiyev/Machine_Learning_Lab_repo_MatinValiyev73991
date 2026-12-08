import json
import os
from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp
from torchvision import datasets, transforms

from app import app, LOG_PATH


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and recent distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts = np.histogram(expected, bins=bin_edges)[0] / len(expected)
    act_counts = np.histogram(actual, bins=bin_edges)[0] / len(actual)

    exp_counts = np.clip(exp_counts, 1e-6, None)
    act_counts = np.clip(act_counts, 1e-6, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))

def load_recent_mean_pixels(log_path: str, limit: int = 200) -> np.ndarray:
    values = []
    if not os.path.exists(log_path):
        return np.array(values, dtype=np.float32)
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "mean_pixel" in rec:
                    values.append(rec["mean_pixel"])
            except json.JSONDecodeError:
                continue
    return np.array(values[-limit:], dtype=np.float32)


def main():
    # 1. Load Fashion-MNIST training reference distribution (normalized to [-1, 1] like model inputs)
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    rng = np.random.RandomState(42)
    ref_indices = rng.choice(len(train_ds), size=1000, replace=False)

    ref_means = []
    for idx in ref_indices:
        img = train_ds[int(idx)][0].numpy()
        norm_img = (img - 0.5) / 0.5
        ref_means.append(float(norm_img.mean()))
    ref_means = np.array(ref_means, dtype=np.float32)

    # 2. Send 200 clean in-distribution requests to simulate normal production traffic
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    with TestClient(app) as client:
        for i in range(200):
            img_2d = test_ds[i][0].squeeze(0).numpy().tolist()
            res = client.post("/predict", json={"image": img_2d})
            assert res.status_code == 200

        clean_recent = load_recent_mean_pixels(LOG_PATH, limit=200)
        ks_stat_clean, p_val_clean = ks_2samp(ref_means, clean_recent)
        psi_clean = compute_psi(ref_means, clean_recent)
        alert_clean = (p_val_clean < 0.01) or (psi_clean > 0.2)

        print("=== Phase 1: Normal Production Traffic (No Drift) ===")
        print(f"KS Statistic: {ks_stat_clean:.4f} | p-value: {p_val_clean:.4e} | PSI: {psi_clean:.4f}")
        print(f"Alert Triggered (p < 0.01 or PSI > 0.2): {alert_clean}\n")

        # 3. Simulate Data Drift (brightness/sensor shift +0.25 clipped to [0, 1])
        for i in range(200, 400):
            shifted = np.clip(test_ds[i][0].squeeze(0).numpy() + 0.25, 0.0, 1.0)
            res = client.post("/predict", json={"image": shifted.tolist()})
            assert res.status_code == 200

    drifted_recent = load_recent_mean_pixels(LOG_PATH, limit=200)
    ks_stat_drift, p_val_drift = ks_2samp(ref_means, drifted_recent)
    psi_drift = compute_psi(ref_means, drifted_recent)
    alert_drift = bool((p_val_drift < 0.01) or (psi_drift > 0.2))

    print("=== Phase 2: Simulated Drift Traffic (+0.25 Brightness Shift) ===")
    print(f"KS Statistic: {ks_stat_drift:.4f} | p-value: {p_val_drift:.4e} | PSI: {psi_drift:.4f}")
    print(f"Alert Triggered (p < 0.01 or PSI > 0.2): {alert_drift}")

    if alert_drift:
        alert_event = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event_type": "DRIFT_ALERT",
            "severity": "CRITICAL",
            "ks_statistic": round(float(ks_stat_drift), 4),
            "ks_p_value": float(f"{p_val_drift:.4e}"),
            "psi": round(float(psi_drift), 4),
            "threshold_rule": "p < 0.01 or PSI > 0.2",
            "message": "Input feature distribution drifted significantly from Fashion-MNIST training baseline.",
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(alert_event) + "\n")
        print(f"\n[ALERT LOGGED] Appended DRIFT_ALERT entry to '{LOG_PATH}'")


if __name__ == "__main__":
    main()