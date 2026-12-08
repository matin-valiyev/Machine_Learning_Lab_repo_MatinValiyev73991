# Lab 10: MLOps Retraining Policy & Hidden Technical Debt Analysis

## 1. Automated Retraining Trigger Policy
To prevent silent model degradation in production while avoiding unnecessary retraining churn on transient noise, retraining of `BigCNN` (`baseline_cnn.pth`) is governed by the following policy:

* **Trigger Condition 1 (Sustained Data Drift):** A statistical drift alert (`KS test p-value < 0.01` OR `Population Stability Index PSI > 0.2` computed over rolling windows of $N = 200$ requests against the training reference distribution) fires for **3 consecutive days**. Requiring 3 consecutive days filters out single-day anomalies (e.g., temporary holiday traffic spikes) while catching genuine domain shift.
* **Trigger Condition 2 (Performance Degradation):** Rolling evaluation accuracy on newly labeled production samples drops by **> 5.0%** relative to the Lab 8 baseline (`91.83% - 5.00% = 86.83%`).
* **Retraining & Promotion Workflow:**
  1. Combine the original Fashion-MNIST training set with stratified, human-verified recent production samples.
  2. Retrain `BigCNN` with fixed seed (`42`) and identical preprocessing (`(x - 0.5) / 0.5`).
  3. Run the automated CI regression gate (`pytest`, requiring accuracy $\ge 89.83\%$ on the fixed 1,000-image benchmark) before promoting the new artifact to `/predict`.

---

## 2. Two Sources of Hidden Technical Debt in This System

### Source 1: Training–Serving Preprocessing Skew & Disconnected Pipeline Code
* **Where it exists in our system:** Training preprocessing (`transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])`) is defined inside an offline training script (`Lab7/task1_baseline.py`), whereas inference preprocessing is re-implemented separately inside `preprocess_and_validate()` in `Lab 10/app.py`.
* **Why it is dangerous:** During Lab 10 development, omitting `(arr - 0.5) / 0.5` in the initial serving draft caused silent semantic corruption—the API returned valid HTTP `200` JSON responses with no exceptions, yet accuracy collapsed from `91.83%` to `55.20%`. Without a shared preprocessing module or artifact-bundled pipeline (e.g., ONNX graph with embedded normalization), any future change to normalization constants during retraining can silently break production accuracy.

### Source 2: Synchronous File-Based Logging & Single-Worker Bottleneck ("Glue Code" & Scalability Debt)
* **Where it exists in our system:** Every `/predict` call synchronously opens and appends a JSON line to `logs/requests.jsonl` inside the request-handling path on a single Uvicorn worker, with no log rotation, asynchronous queue, or distributed metrics store.
* **Why it is dangerous:** Under Locust load testing, single-user `p50` latency was `7.00 ms`, but at `100` concurrent users `p50` degraded to `310.00 ms` and `p99` reached `590.00 ms` (~437× slower than Lab 9 offline inference) due to GIL contention and synchronous disk I/O blocking the worker thread. Furthermore, unbounded appending to a local `.jsonl` file will eventually exhaust disk space on a production host and does not scale across multiple container replicas.