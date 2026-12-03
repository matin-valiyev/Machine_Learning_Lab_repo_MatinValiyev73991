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

    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    warmup_runs = 10
    timed_runs = 100

    p50_latencies = []
    throughputs = []

    print("=== Task 3: Throughput Scaling Across Batch Sizes ===")
    print(f"{'Batch Size':>10} | {'p50 Latency (ms)':>16} | {'Throughput (samples/s)':>22}")
    print("-" * 55)

    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, 1, 28, 28)

            # Warm-up
            for _ in range(warmup_runs):
                _ = model(x)

            # Timed runs
            lats_sec = []
            for _ in range(timed_runs):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                lats_sec.append(t1 - t0)

            p50_sec = float(np.percentile(lats_sec, 50))
            tp = bs / p50_sec  # samples per second using median batch latency

            p50_latencies.append(p50_sec * 1000.0)
            throughputs.append(tp)
            print(f"{bs:>10} | {p50_sec * 1000.0:>16.4f} | {tp:>22.2f}")

    best_idx = int(np.argmax(throughputs))
    print("-" * 55)
    print(f"Peak Throughput: {throughputs[best_idx]:.2f} samples/s at batch_size = {batch_sizes[best_idx]}")

    # Plot Throughput & Per-Sample Latency vs Batch Size
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(batch_sizes, throughputs, marker="o", linewidth=2, color="#2B5B84")
    axes[0].axvline(batch_sizes[best_idx], color="red", linestyle="--", label=f"Peak @ BS={batch_sizes[best_idx]}")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(batch_sizes)
    axes[0].set_xticklabels([str(b) for b in batch_sizes])
    axes[0].set_title("Throughput vs. Batch Size")
    axes[0].set_xlabel("Batch Size (log2 scale)")
    axes[0].set_ylabel("Throughput (samples/sec)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    per_sample_ms = [lat / bs for lat, bs in zip(p50_latencies, batch_sizes)]
    axes[1].plot(batch_sizes, per_sample_ms, marker="s", linewidth=2, color="#DD8452")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(batch_sizes)
    axes[1].set_xticklabels([str(b) for b in batch_sizes])
    axes[1].set_title("Amortized Latency per Sample vs. Batch Size")
    axes[1].set_xlabel("Batch Size (log2 scale)")
    axes[1].set_ylabel("Latency per Sample (ms)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("task3_batch_throughput.png", dpi=150)
    print("Saved plot to 'task3_batch_throughput.png'")

if __name__ == "__main__":
    main()