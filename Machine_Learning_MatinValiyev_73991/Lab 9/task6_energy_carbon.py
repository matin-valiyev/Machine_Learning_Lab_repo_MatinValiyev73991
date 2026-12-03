import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker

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
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # --- 1. Measure ONE Training Run (1 full epoch = 60,000 samples) ---
    train_model = BigCNN()
    optimizer = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_model.train()

    tracker_train = EmissionsTracker(
        project_name="Lab9_Training_1Epoch",
        output_file="emissions_train.csv",
        log_level="error",
        save_to_file=True,
    )
    t0 = time.perf_counter()
    tracker_train.start()
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = train_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    train_co2_kg = tracker_train.stop()
    train_sec = time.perf_counter() - t0
    train_kwh = tracker_train.final_emissions_data.energy_consumed
    train_joules = train_kwh * 3_600_000.0
    train_co2_g = (train_co2_kg or 0.0) * 1000.0

    # --- 2. Measure ONE Inference Run (full 10,000-sample test set) ---
    inf_model = BigCNN()
    inf_model.load_state_dict(torch.load("baseline_cnn.pth", weights_only=True, map_location="cpu"))
    inf_model.eval()

    tracker_inf = EmissionsTracker(
        project_name="Lab9_Inference_TestSet",
        output_file="emissions_inference.csv",
        log_level="error",
        save_to_file=True,
    )
    t0 = time.perf_counter()
    tracker_inf.start()
    with torch.no_grad():
        for images, _ in test_loader:
            _ = inf_model(images)
    inf_co2_kg = tracker_inf.stop()
    inf_sec = time.perf_counter() - t0
    inf_kwh = tracker_inf.final_emissions_data.energy_consumed
    inf_joules = inf_kwh * 3_600_000.0
    inf_co2_g = (inf_co2_kg or 0.0) * 1000.0

    print("=== Task 6: Energy & Carbon Estimation (CodeCarbon) ===")
    print(f"{'Workload':<28} | {'Duration (s)':>12} | {'Energy (J)':>12} | {'Energy (kWh)':>14} | {'CO2eq (g)':>12}")
    print("-" * 88)
    print(f"{'1 Training Epoch (60k)':<28} | {train_sec:>12.2f} | {train_joules:>12.2f} | {train_kwh:>14.8f} | {train_co2_g:>12.6f}")
    print(f"{'1 Inference Pass (10k)':<28} | {inf_sec:>12.2f} | {inf_joules:>12.2f} | {inf_kwh:>14.8f} | {inf_co2_g:>12.6f}")
    if inf_joules > 0:
        print(f"\nTraining-to-Inference Energy Ratio: {train_joules / inf_joules:.2f}x")

    print("\nWhy these figures are estimates (Reddi §12.8 & §18.3):")
    print("1. Power Modeling vs. Direct Sensor: Without kernel-level RAPL access on Windows, CodeCarbon")
    print("   estimates CPU wattage from TDP/utilization heuristics and RAM power at ~0.375 W/GB.")
    print("2. System Boundary Omissions: Screen, fans, VRM/charger losses, and background OS tasks")
    print("   are excluded or not isolated from the Python process.")
    print("3. Grid Carbon Intensity & Embodied Carbon: Regional gCO2/kWh uses average grid data")
    print("   rather than real-time marginal generation, and excludes hardware manufacturing emissions.")

if __name__ == "__main__":
    main()