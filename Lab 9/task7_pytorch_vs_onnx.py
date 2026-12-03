import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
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
    # Identical controlled parameters from benchmark_protocol.md
    warmup_runs = 10
    timed_runs = 100
    x_torch = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    x_numpy = x_torch.numpy()

    # 1. Load PyTorch model
    pt_model = BigCNN()
    pt_model.load_state_dict(torch.load("baseline_cnn.pth", weights_only=True, map_location="cpu"))
    pt_model.eval()

    # 2. Load ONNX Runtime session (explicitly align thread settings with PyTorch)
    num_threads = torch.get_num_threads()
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    ort_session = ort.InferenceSession(
        "baseline_cnn.onnx",
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"]
    )

    # Verify numerical equivalence first
    with torch.no_grad():
        pt_ref = pt_model(x_torch).numpy()
    ort_ref = ort_session.run(None, {"input": x_numpy})[0]
    max_diff = float(np.max(np.abs(pt_ref - ort_ref)))

    # 3. Benchmark PyTorch (10 warm-up, 100 timed)
    pt_lats = []
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = pt_model(x_torch)
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = pt_model(x_torch)
            t1 = time.perf_counter()
            pt_lats.append((t1 - t0) * 1000.0)

    # 4. Benchmark ONNX Runtime (10 warm-up, 100 timed)
    ort_inputs = {"input": x_numpy}
    for _ in range(warmup_runs):
        _ = ort_session.run(None, ort_inputs)
    ort_lats = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = ort_session.run(None, ort_inputs)
        t1 = time.perf_counter()
        ort_lats.append((t1 - t0) * 1000.0)

    pt_arr = np.array(pt_lats)
    ort_arr = np.array(ort_lats)

    pt_mean, pt_std = np.mean(pt_arr), np.std(pt_arr, ddof=1)
    ort_mean, ort_std = np.mean(ort_arr), np.std(ort_arr, ddof=1)
    pt_p50, pt_p95, pt_p99 = np.percentile(pt_arr, [50, 95, 99])
    ort_p50, ort_p95, ort_p99 = np.percentile(ort_arr, [50, 95, 99])

    # Run-to-run variation & effect size (Cohen's d)
    diff_mean = pt_mean - ort_mean
    diff_p50 = pt_p50 - ort_p50
    pooled_std = np.sqrt((pt_std ** 2 + ort_std ** 2) / 2.0)
    cohens_d = abs(diff_mean) / pooled_std if pooled_std > 0 else 0.0
    speedup_p50 = pt_p50 / ort_p50

    exceeds_variation = abs(diff_mean) > pooled_std

    print("=== Task 7: PyTorch vs. ONNX Runtime (Controlled Protocol, n=100) ===")
    print(f"Threads aligned: {num_threads} | Max output diff: {max_diff:.2e}\n")
    print(f"{'Runtime':<16} | {'Mean (ms)':>10} | {'Std (ms)':>10} | {'p50 (ms)':>10} | {'p95 (ms)':>10} | {'p99 (ms)':>10}")
    print("-" * 78)
    print(f"{'PyTorch CPU':<16} | {pt_mean:>10.4f} | {pt_std:>10.4f} | {pt_p50:>10.4f} | {pt_p95:>10.4f} | {pt_p99:>10.4f}")
    print(f"{'ONNX Runtime':<16} | {ort_mean:>10.4f} | {ort_std:>10.4f} | {ort_p50:>10.4f} | {ort_p95:>10.4f} | {ort_p99:>10.4f}")
    print("-" * 78)
    print(f"Median (p50) Speedup (PyTorch / ORT) : {speedup_p50:.2f}x (delta = {diff_p50:+.4f} ms)")
    print(f"Mean Difference                      : {diff_mean:+.4f} ms")
    print(f"Pooled Run-to-Run Std Dev            : {pooled_std:.4f} ms")
    print(f"Cohen's d Effect Size                : {cohens_d:.2f}")
    verdict = "YES — difference exceeds run-to-run variation" if exceeds_variation else "NO — difference is within run-to-run variation (noise)"
    print(f"Statistically Meaningful Verdict     : {verdict}")

    # Plot Distribution Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    axes[0].boxplot([pt_arr, ort_arr], tick_labels=["PyTorch CPU", "ONNX Runtime"], showfliers=False)
    axes[0].set_title("Latency Distribution (Outliers Hidden)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].grid(alpha=0.3)

    metrics = ["p50", "p95", "p99"]
    pt_vals = [pt_p50, pt_p95, pt_p99]
    ort_vals = [ort_p50, ort_p95, ort_p99]
    x_pos = np.arange(len(metrics))
    width = 0.35
    axes[1].bar(x_pos - width / 2, pt_vals, width, label="PyTorch CPU", color="#4C72B0")
    axes[1].bar(x_pos + width / 2, ort_vals, width, label="ONNX Runtime", color="#55A868")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(metrics)
    axes[1].set_title("Latency Percentiles: PyTorch vs. ONNX Runtime")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("task7_pt_vs_onnx.png", dpi=150)
    print("\nSaved plot to 'task7_pt_vs_onnx.png'")

if __name__ == "__main__":
    main()