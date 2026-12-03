import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# 1. Reproducibility & Controlled Setup (Seed 42)
torch.manual_seed(42)
np.random.seed(42)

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

def main():
    # Load trained Fashion-MNIST CNN
    model = BigCNN()
    model.load_state_dict(torch.load("baseline_cnn.pth", weights_only=True, map_location="cpu"))
    model.eval()

    # Load one real Fashion-MNIST test sample (1, 1, 28, 28)
    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    sample_img, _ = test_ds[0]
    x = sample_img.unsqueeze(0)  # shape: (1, 1, 28, 28)

    warmup_runs = 10
    timed_runs = 100

    warmup_latencies_ms = []
    steady_latencies_ms = []

    with torch.no_grad():
        # Warm-up phase (recorded separately to inspect cold-start effects)
        for _ in range(warmup_runs):
            t0 = time.perf_counter()
            _ = model(x)
            t1 = time.perf_counter()
            warmup_latencies_ms.append((t1 - t0) * 1000.0)

        # Steady-state measurement phase (100 repetitions)
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = model(x)
            t1 = time.perf_counter()
            steady_latencies_ms.append((t1 - t0) * 1000.0)

    warm = np.array(warmup_latencies_ms)
    steady = np.array(steady_latencies_ms)

    p50 = np.percentile(steady, 50)
    p95 = np.percentile(steady, 95)
    p99 = np.percentile(steady, 99)
    mean_ms = np.mean(steady)
    std_ms = np.std(steady)
    throughput = 1000.0 / mean_ms

    print("=== Task 2: Single-Sample Latency & Cold-Start Results ===")
    print(f"Run #1 (Cold Start) : {warm[0]:.4f} ms")
    print(f"Warm-up Mean (1-10) : {np.mean(warm):.4f} ms")
    print(f"Steady-State Mean   : {mean_ms:.4f} ms (std: {std_ms:.4f} ms)")
    print(f"p50 (Median)        : {p50:.4f} ms")
    print(f"p95                 : {p95:.4f} ms")
    print(f"p99                 : {p99:.4f} ms")
    print(f"Cold-Start Ratio    : {warm[0] / p50:.2f}x slower than p50")
    print(f"Mean Throughput     : {throughput:.2f} samples/sec")

    # Plot Histogram + Cold-Start Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Steady-State Latency Histogram with p50, p95, p99
    axes[0].hist(steady, bins=20, color="#4C72B0", edgecolor="black", alpha=0.85)
    axes[0].axvline(p50, color="green", linestyle="--", linewidth=2, label=f"p50 = {p50:.3f} ms")
    axes[0].axvline(p95, color="orange", linestyle="--", linewidth=2, label=f"p95 = {p95:.3f} ms")
    axes[0].axvline(p99, color="red", linestyle="--", linewidth=2, label=f"p99 = {p99:.3f} ms")
    axes[0].set_title("Single-Sample Steady-State Latency (n=100)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Right: Run-by-Run Trace showing Cold Start vs Steady State
    all_runs = np.concatenate([warm, steady])
    axes[1].plot(range(1, len(all_runs) + 1), all_runs, marker="o", markersize=3, linewidth=1, color="#2B5B84")
    axes[1].axvspan(1, warmup_runs, color="salmon", alpha=0.25, label="Warm-up (Cold-Start Window)")
    axes[1].axhline(p50, color="green", linestyle="--", linewidth=1.5, label=f"Steady p50 ({p50:.3f} ms)")
    axes[1].set_title("Per-Iteration Latency: Cold Start vs. Steady State")
    axes[1].set_xlabel("Iteration Number")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("task2_latency_hist.png", dpi=150)
    print("Saved plot to 'task2_latency_hist.png'")

if __name__ == "__main__":
    main()