=== Task 4: Online Locust Load-Test Table vs. Lab 9 Offline Latency ===
Lab 9 Offline PyTorch CPU Baseline: p50 = 0.71 ms | p95 = 0.85 ms | p99 = 1.05 ms

| Concurrency (Users) | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | p50 Slowdown vs Offline |
|---------------------|----------|----------|----------|----------|----------|--------------------|-------------------------|
| 1                   | 172      | 0        | 7.00     | 8.00     | 45.00    | 20.13              | 9.9                   x |
| 10                  | 1492     | 0        | 20.00    | 38.00    | 68.00    | 164.04             | 28.2                  x |
| 50                  | 1991     | 0        | 150.00   | 200.00   | 410.00   | 217.91             | 211.3                 x |
| 100                 | 2111     | 0        | 310.00   | 420.00   | 590.00   | 231.57             | 436.6                 x |
