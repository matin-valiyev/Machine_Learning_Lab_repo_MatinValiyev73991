import csv
import os
import subprocess
import sys
import time
import urllib.request

CONCURRENCIES = [1, 10, 50, 100]
HOST = "http://127.0.0.1:8000"
OFFLINE_LAB9_P50_MS = 0.71  # Lab 9 PyTorch CPU steady-state p50 (ms)
OFFLINE_LAB9_P95_MS = 0.85  # Lab 9 PyTorch CPU steady-state p95 (ms)
OFFLINE_LAB9_P99_MS = 1.05  # Lab 9 PyTorch CPU steady-state p99 (ms)


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("FastAPI server did not start within timeout.")


def main():
    os.makedirs("locust_out", exist_ok=True)
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_server(f"{HOST}/health")
        print("FastAPI server started on http://127.0.0.1:8000\n")

        results = []
        for users in CONCURRENCIES:
            csv_prefix = os.path.join("locust_out", f"c_{users}")
            spawn_rate = min(users, 25)
            cmd = [
                sys.executable, "-m", "locust",
                "-f", "locustfile.py",
                "--headless",
                "-u", str(users),
                "-r", str(spawn_rate),
                "-t", "10s",
                "--host", HOST,
                "--csv", csv_prefix,
                "--only-summary",
            ]
            print(f"Running Locust load test: concurrency = {users} users (10s)...")
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            stats_file = f"{csv_prefix}_stats.csv"
            with open(stats_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["Name"] == "/predict":
                        results.append({
                            "users": users,
                            "requests": int(row["Request Count"]),
                            "failures": int(row["Failure Count"]),
                            "p50": float(row["50%"]),
                            "p95": float(row["95%"]),
                            "p99": float(row["99%"]),
                            "rps": float(row["Requests/s"]),
                        })

        header = (
            "=== Task 4: Online Locust Load-Test Table vs. Lab 9 Offline Latency ===\n"
            f"Lab 9 Offline PyTorch CPU Baseline: p50 = {OFFLINE_LAB9_P50_MS:.2f} ms | "
            f"p95 = {OFFLINE_LAB9_P95_MS:.2f} ms | p99 = {OFFLINE_LAB9_P99_MS:.2f} ms\n\n"
            "| Concurrency (Users) | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | p50 Slowdown vs Offline |\n"
            "|---------------------|----------|----------|----------|----------|----------|--------------------|-------------------------|\n"
        )
        rows_md = ""
        for r in results:
            slowdown = r["p50"] / OFFLINE_LAB9_P50_MS
            rows_md += (
                f"| {r['users']:<19} | {r['requests']:<8} | {r['failures']:<8} | "
                f"{r['p50']:<8.2f} | {r['p95']:<8.2f} | {r['p99']:<8.2f} | "
                f"{r['rps']:<18.2f} | {slowdown:<22.1f}x |\n"
            )

        report = header + rows_md
        print("\n" + report)
        with open("load_test_results.md", "w", encoding="utf-8") as f:
            f.write(report)
        print("Saved graded table to 'load_test_results.md'")

    finally:
        server_proc.terminate()
        server_proc.wait(timeout=5)


if __name__ == "__main__":
    main()