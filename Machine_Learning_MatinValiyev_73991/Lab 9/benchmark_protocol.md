# Lab 9 Controlled Benchmark Protocol (Pre-Measurement Specification)

## 1. System Under Test (SUT) & Software Stack (Reddi §12.4 Checklist)
- **Hardware Platform:** Lenovo LOQ Laptop
- **CPU:** AMD Ryzen 7 7435HS (8 physical cores / 16 logical threads, Zen 3+, 3.1 GHz base / 4.55 GHz boost)
- **Execution Device:** CPU (`CPUExecutionProvider` / PyTorch CPU backend)
- **OS & Python Environment:** Windows 11 (Build 26300), Python 3.14, PyTorch, ONNX Runtime, NumPy, CodeCarbon
- **Model / Workload:** `BigCNN` trained on Fashion-MNIST (`baseline_cnn.pth` and `baseline_cnn.onnx`), input tensor shape `(1, 1, 28, 28)` in FP32.

## 2. Workload, Metrics & Granularity (§12.4–12.6)
- **Primary Workload (Task 1 & 2):** Single-sample inference (`batch_size = 1`) on Fashion-MNIST test samples.
- **Secondary Workloads (Tasks 3–7):**
  - Batch throughput scaling across `batch_size in [1, 2, 4, 8, 16, 32, 64, 128]`.
  - CPU intra-op thread scaling across `threads in [1, 2, 4, 8, 16]`.
  - Roofline microbenchmarks: FP32 dense matrix multiplication ($n \in [128, 256, 512, 1024, 2048]$) and FP32 element-wise vector addition.
  - Energy & carbon estimation via CodeCarbon (1 training epoch vs. 1 inference pass).
  - Runtime comparison: PyTorch eager inference vs. ONNX Runtime under identical protocol parameters.
- **Metrics Reported:**
  - Single-sample latency distribution: **p50 (median)**, **p95**, **p99**, mean, standard deviation (ms), plus cold-start vs. steady-state behavior.
  - Throughput: **samples / second** ($\text{batch\_size} / \text{latency\_sec}$).
  - Roofline metrics: Achieved **GFLOP/s** ($2n^3 / t$) and **memory bandwidth in GB/s** ($3 \times 4 \times N / t$).

## 3. Experimental Controls & Reproducibility Rules (§12.4 & §12.9)
- **Deterministic Seed:** `42` (`torch.manual_seed(42)`, `np.random.seed(42)`).
- **Warm-up & Timed Repetitions:** `10` un-timed warm-up iterations (recorded separately only to observe cold-start behavior) followed by `100` timed steady-state iterations.
- **High-Resolution Timer:** `time.perf_counter()` used for all wall-clock intervals.
- **Inference Mode:** `model.eval()` wrapped in `with torch.no_grad():` so autograd graphs and dropout/batchnorm training paths are disabled.
- **Environmental Controls:**
  1. Laptop connected to AC wall charger (High Performance / balanced AC power plan; no battery throttling).
  2. All non-essential background applications (browsers, Discord, Steam, games, background updaters) closed prior to execution.
  3. Default thread count pinned during baseline runs to avoid OS scheduling jitter.