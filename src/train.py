
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from autoencoder import FraudAutoencoder


# --------------------------------------------------
# 1. REPRODUCIBILITY AND CONFIGURATION
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(4)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "preprocessed_data.npz"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "autoencoder.pth"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
HISTORY_PATH = REPORT_DIR / "training_history.csv"

EPOCHS = 30
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
PATIENCE = 5
THRESHOLD_PERCENTILE = 99.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("          FRAUDGUARD AI - AUTOENCODER TRAINING")
print("=" * 65)

print(f"\nDevice: {DEVICE}")

# --------------------------------------------------
# 2. LOAD PREPROCESSED DATA
# --------------------------------------------------

print("\n[1] Loading preprocessed data...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Preprocessed data not found. Run preprocessing.py first."
    )

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_validation = data["X_validation"]

input_dim = X_train.shape[1]

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_validation):,}")
print(f"Input features: {input_dim}")

# --------------------------------------------------
# 3. CREATE DATA LOADERS
# --------------------------------------------------

train_tensor = torch.from_numpy(X_train)

train_dataset = TensorDataset(train_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

validation_tensor = torch.from_numpy(X_validation).to(DEVICE)

# --------------------------------------------------
# 4. INITIALIZE AUTOENCODER
# --------------------------------------------------

print("\n[2] Initializing autoencoder...")

model = FraudAutoencoder(input_dim=input_dim).to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5
)

print(model)

# --------------------------------------------------
# 5. VALIDATION FUNCTION
# --------------------------------------------------

def calculate_validation_loss():

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for start in range(0, len(validation_tensor), BATCH_SIZE):

            batch = validation_tensor[
                start:start + BATCH_SIZE
            ]

            reconstructed = model(batch)

            loss = criterion(reconstructed, batch)

            total_loss += loss.item() * len(batch)
            total_samples += len(batch)

    return total_loss / total_samples


# --------------------------------------------------
# 6. TRAINING WITH EARLY STOPPING
# --------------------------------------------------

print("\n[3] Starting model training...")

best_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0
    total_samples = 0

    for (batch,) in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = criterion(reconstructed, batch)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * len(batch)
        total_samples += len(batch)

    train_loss = total_train_loss / total_samples
    validation_loss = calculate_validation_loss()

    history.append({
        "epoch": epoch + 1,
        "training_loss": train_loss,
        "validation_loss": validation_loss
    })

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Validation Loss: {validation_loss:.6f}"
    )

    if validation_loss < best_loss - 1e-7:

        best_loss = validation_loss
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\n[INFO] Early stopping activated.")
        break

# --------------------------------------------------
# 7. RESTORE BEST MODEL
# --------------------------------------------------

print("\n[4] Loading best model checkpoint...")

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

# --------------------------------------------------
# 8. CALCULATE RECONSTRUCTION ERRORS
# --------------------------------------------------

print("\n[5] Calculating validation reconstruction errors...")

validation_errors = []

with torch.no_grad():

    for start in range(0, len(validation_tensor), BATCH_SIZE):

        batch = validation_tensor[
            start:start + BATCH_SIZE
        ]

        reconstructed = model(batch)

        errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=1
        )

        validation_errors.extend(
            errors.cpu().numpy()
        )

validation_errors = np.asarray(validation_errors)

# --------------------------------------------------
# 9. CALIBRATE ANOMALY THRESHOLD
# --------------------------------------------------

threshold = float(
    np.percentile(
        validation_errors,
        THRESHOLD_PERCENTILE
    )
)

print("\n[6] Threshold calibration")

print(f"Percentile: {THRESHOLD_PERCENTILE}")
print(f"Anomaly threshold: {threshold:.8f}")

# --------------------------------------------------
# 10. SAVE THRESHOLD AND MODEL CONFIGURATION
# --------------------------------------------------

threshold_config = {
    "threshold": threshold,
    "calibration_percentile": THRESHOLD_PERCENTILE,
    "validation_samples": int(len(validation_errors)),
    "best_epoch": best_epoch,
    "best_validation_loss": float(best_loss),
    "input_features": int(input_dim),
    "architecture": "30-24-16-8-16-24-30",
    "training_labels_used": False,
    "validation_labels_used": False,
    "threshold_selection": "Normal validation reconstruction error percentile"
}

with open(THRESHOLD_PATH, "w", encoding="utf-8") as file:
    json.dump(threshold_config, file, indent=4)

pd.DataFrame(history).to_csv(
    HISTORY_PATH,
    index=False
)

# --------------------------------------------------
# 11. FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("             TRAINING COMPLETED")
print("=" * 65)

print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_loss:.8f}")
print(f"Anomaly threshold: {threshold:.8f}")

print("\nSaved artifacts:")
print("models/autoencoder.pth")
print("models/threshold.json")
print("reports/training_history.csv")

print("\n[SUCCESS] AUTOENCODER TRAINED SUCCESSFULLY!")
print("=" * 65)
