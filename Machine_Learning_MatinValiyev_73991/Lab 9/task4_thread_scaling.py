import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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
    model = BigCNN()
    model.load_state_dict(torch.load("baseline_cnn.pth", weights_only=True, map_location="cpu"))
    model.eval()

    max_threads = os.cpu_count() or 16
    thread_counts = sorted(list({1, 2, 4, 8, max_threads}))
    warmup_runs = 10
    timed_runs = 100

    # Use batch_size=32 so workload has enough parallel work across cores
    x = torch.randn(32, 1, 28, 28)

    p50_latencies = []
    speedups = []

    print(f"=== Task 4: CPU Thread Scaling (Max Logical Threads = {max_threads}, Batch = 32) ===")
    print(f"{'Threads':>8} | {'p50 Latency (ms)':>16} | {'Measured Speedup':>16} | {'Ideal Speedup':>13}")
    print("-" * 62)

    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)

            # Warm-up
            for _ in range(warmup_runs):
                _ = model(x)

            # Timed runs
            lats_ms = []
            for _ in range(timed_runs):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                lats_ms.append((t1 - t0) * 1000.0)

            p50_ms = float(np.percentile(lats_ms, 50))
            p50_latencies.append(p50_ms)
            sp = p50_latencies[0] / p50_ms
            speedups.append(sp)
            print(f"{t:>8} | {p50_ms:>16.4f} | {sp:>15.2f}x | {t:>12.2f}x")

    # Plot Measured Speedup vs Ideal Linear Speedup
    plt.figure(figsize=(7.5, 5))
    plt.plot(thread_counts, speedups, marker="o", linewidth=2, color="#2B5B84", label="Measured Speedup (BigCNN BS=32)")
    plt.plot(thread_counts, thread_counts, linestyle="--", linewidth=2, color="gray", label="Ideal Linear Speedup (y = x)")
    plt.axvline(8, color="orange", linestyle=":", linewidth=1.5, label="Physical Cores = 8 (Ryzen 7 7435HS)")
    plt.xticks(thread_counts, [str(t) for t in thread_counts])
    plt.title("CPU Thread Scaling: Measured vs. Ideal Linear Speedup")
    plt.xlabel("Number of CPU Threads")
    plt.ylabel("Speedup Relative to 1 Thread (x)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("task4_thread_scaling.png", dpi=150)
    print("-" * 62)
    print("Saved plot to 'task4_thread_scaling.png'")

if __name__ == "__main__":
    main()