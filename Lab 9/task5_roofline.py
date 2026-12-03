import time
import numpy as np
import torch
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

# AMD Ryzen 7 7435HS Published Theoretical Hardware Peaks:
# - 8 Zen 3+ cores, up to 4.55 GHz boost, 16 FP32 FLOPs/cycle (2x 256-bit AVX2 FMA) = 582.4 GFLOP/s
# - Dual-channel DDR5-4800 = 2 * 8 bytes * 4.8 GT/s = 76.8 GB/s
PEAK_GFLOPS = 582.4
PEAK_BW_GBS = 76.8
RIDGE_POINT = PEAK_GFLOPS / PEAK_BW_GBS  # ~7.58 FLOP/Byte

def bench_op(fn, warmup=10, reps=100):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return float(np.percentile(times, 50))

def main():
    sizes = [128, 256, 512, 1024, 2048]
    matmul_results = []

    print("=== Task 5: Roofline-Style Experiment (AMD Ryzen 7 7435HS) ===")
    print(f"Published Theoretical Peaks: Compute = {PEAK_GFLOPS:.1f} GFLOP/s | Memory BW = {PEAK_BW_GBS:.1f} GB/s | Ridge Point = {RIDGE_POINT:.2f} FLOP/B\n")
    print("--- 1. Dense FP32 Matrix Multiplication (C = A @ B) ---")
    print(f"{'n':>6} | {'p50 Time (ms)':>13} | {'Achieved GFLOP/s':>16} | {'Op Intensity (FLOP/B)':>21} | {'Classification':>14}")
    print("-" * 82)

    for n in sizes:
        A = torch.randn(n, n, dtype=torch.float32)
        B = torch.randn(n, n, dtype=torch.float32)

        t_sec = bench_op(lambda: torch.matmul(A, B), warmup=10, reps=100)
        flops = 2.0 * (n ** 3)
        bytes_moved = 3.0 * 4.0 * (n ** 2)  # minimum compulsory traffic: read A, read B, write C (FP32)
        gflops = (flops / t_sec) / 1e9
        oi = flops / bytes_moved
        bound = "Compute-bound" if oi >= RIDGE_POINT else "Memory-bound"

        matmul_results.append((n, t_sec * 1000.0, gflops, oi, bound))
        print(f"{n:>6} | {t_sec * 1000.0:>13.4f} | {gflops:>16.2f} | {oi:>21.2f} | {bound:>14}")

    print("\n--- 2. Element-Wise FP32 Vector Addition (z = x + y) ---")
    vec_sizes = [1_000_000, 10_000_000, 50_000_000]
    add_results = []
    print(f"{'N (elements)':>12} | {'p50 Time (ms)':>13} | {'Achieved BW (GB/s)':>18} | {'Achieved GFLOP/s':>16} | {'Op Intensity':>12}")
    print("-" * 82)

    for N in vec_sizes:
        x = torch.randn(N, dtype=torch.float32)
        y = torch.randn(N, dtype=torch.float32)

        t_sec = bench_op(lambda: torch.add(x, y), warmup=10, reps=100)
        bytes_moved = 3.0 * 4.0 * N  # read x (4B), read y (4B), write z (4B)
        flops = 1.0 * N
        bw_gbs = (bytes_moved / t_sec) / 1e9
        gflops = (flops / t_sec) / 1e9
        oi = flops / bytes_moved  # 1 / 12 = 0.0833 FLOP/Byte

        add_results.append((N, t_sec * 1000.0, bw_gbs, gflops, oi))
        print(f"{N:>12,} | {t_sec * 1000.0:>13.4f} | {bw_gbs:>18.2f} | {gflops:>16.2f} | {oi:>12.4f}")

    # Plot Roofline Model
    oi_grid = np.logspace(-2, 3, 500)
    roofline = np.minimum(PEAK_GFLOPS, PEAK_BW_GBS * oi_grid)

    plt.figure(figsize=(8.5, 5.5))
    plt.loglog(oi_grid, roofline, "k-", linewidth=2.5, label=f"CPU Roofline (Peak={PEAK_GFLOPS} GFLOP/s, BW={PEAK_BW_GBS} GB/s)")
    plt.axvline(RIDGE_POINT, color="gray", linestyle="--", linewidth=1.2, label=f"Ridge Point ({RIDGE_POINT:.2f} FLOP/B)")

    # Plot MatMul points
    mm_oi = [r[3] for r in matmul_results]
    mm_gf = [r[2] for r in matmul_results]
    plt.loglog(mm_oi, mm_gf, "o-", color="#2B5B84", markersize=7, linewidth=1.8, label="FP32 MatMul (n=128..2048)")
    for n, _, gf, oi, _ in matmul_results:
        plt.annotate(f"n={n}", (oi, gf), textcoords="offset points", xytext=(5, 6), fontsize=8.5)

    # Plot Element-wise Add points
    add_oi = [r[4] for r in add_results]
    add_gf = [r[3] for r in add_results]
    plt.loglog(add_oi, add_gf, "s", color="#D95F02", markersize=8, label="FP32 Element-wise Add (Memory-bound)")
    for N, _, bw, gf, oi in add_results:
        plt.annotate(f"N={N//1_000_000}M ({bw:.1f} GB/s)", (oi, gf), textcoords="offset points", xytext=(6, -4), fontsize=8)

    plt.title("Roofline Analysis on AMD Ryzen 7 7435HS (FP32)")
    plt.xlabel("Operational Intensity (FLOP / Byte)")
    plt.ylabel("Attainable / Achieved Performance (GFLOP/s)")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("task5_roofline.png", dpi=150)
    print("\nSaved plot to 'task5_roofline.png'")

if __name__ == "__main__":
    main()