import numpy as np
from locust import HttpUser, between, task

# Pre-generate a pool of realistic normalized [0.0, 1.0] 28x28 images
RNG = np.random.RandomState(42)
SAMPLE_IMAGES = [RNG.rand(28, 28).astype(np.float32).tolist() for _ in range(20)]


class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task(9)
    def predict(self):
        img = SAMPLE_IMAGES[np.random.randint(0, len(SAMPLE_IMAGES))]
        self.client.post("/predict", json={"image": img})

    @task(1)
    def health(self):
        self.client.get("/health")