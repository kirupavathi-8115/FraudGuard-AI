
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

for folder in [MODEL_DIR, OUTPUT_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

print("=" * 65)
print("       FRAUDGUARD AI - DATA PREPROCESSING PIPELINE")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n[1] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if "Class" not in df.columns:
    raise ValueError("Target column 'Class' is missing.")

if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values.")

if not set(df["Class"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected values found in Class column.")

print(f"[SUCCESS] Loaded {len(df):,} transactions.")

# --------------------------------------------------
# 3. SEPARATE FEATURES AND LABELS
# --------------------------------------------------

print("\n[2] Separating features and labels...")

FEATURE_COLUMNS = [
    column for column in df.columns
    if column != "Class"
]

# Class is never included in model input features.
X = df[FEATURE_COLUMNS].copy()
y = df["Class"].copy()

# --------------------------------------------------
# 4. CREATE HELD-OUT TEST SET
# --------------------------------------------------

print("\n[3] Creating independent test dataset...")

X_development, X_test, y_development, y_test = (
    train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
)

# --------------------------------------------------
# 5. SELECT NORMAL TRAINING CANDIDATES
# --------------------------------------------------

print("\n[4] Preparing normal-only training data...")

development_data = X_development.copy()
development_data["Class"] = y_development

normal_data = development_data[
    development_data["Class"] == 0
].drop(columns=["Class"])

# Fraud examples are not used for training.
X_train, X_validation = train_test_split(
    normal_data,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

print(f"Training transactions: {len(X_train):,}")
print(f"Validation transactions: {len(X_validation):,}")
print(f"Test transactions: {len(X_test):,}")

# --------------------------------------------------
# 6. FEATURE SCALING
# --------------------------------------------------

print("\n[5] Applying feature scaling...")

scaler = StandardScaler()

# Fit exclusively on normal training transactions.
X_train_scaled = scaler.fit_transform(X_train)

# Only transform validation and test data.
X_validation_scaled = scaler.transform(X_validation)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------
# 7. SAVE SCALER
# --------------------------------------------------

print("\n[6] Saving preprocessing artifacts...")

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.joblib"
)

# --------------------------------------------------
# 8. SAVE MODEL INPUTS
# --------------------------------------------------

np.savez_compressed(
    OUTPUT_DIR / "preprocessed_data.npz",
    X_train=X_train_scaled.astype(np.float32),
    X_validation=X_validation_scaled.astype(np.float32),
    X_test=X_test_scaled.astype(np.float32),
    y_test=y_test.to_numpy(dtype=np.int64),
    feature_names=np.array(FEATURE_COLUMNS)
)

# Save test transactions separately for dashboard use.
test_transactions = X_test.copy()
test_transactions["Class"] = y_test

test_transactions.to_csv(
    OUTPUT_DIR / "test_transactions.csv",
    index=False
)

# --------------------------------------------------
# 9. GENERATE SPLIT REPORT
# --------------------------------------------------

summary = {
    "total_transactions": int(len(df)),
    "total_features": int(len(FEATURE_COLUMNS)),
    "training_transactions": int(len(X_train)),
    "validation_transactions": int(len(X_validation)),
    "testing_transactions": int(len(X_test)),
    "training_fraud_count": 0,
    "validation_fraud_count": 0,
    "test_normal_count": int((y_test == 0).sum()),
    "test_fraud_count": int((y_test == 1).sum()),
    "test_size_percentage": TEST_SIZE * 100,
    "validation_size_percentage": VALIDATION_SIZE * 100,
    "random_state": RANDOM_STATE,
    "scaler": "StandardScaler",
    "scaler_fitted_on": "Normal training data only",
    "model_features": FEATURE_COLUMNS,
    "fraud_labels_used_for_training": False
}

report_path = REPORT_DIR / "preprocessing_report.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

# --------------------------------------------------
# 10. FINAL VERIFICATION
# --------------------------------------------------

print("\n[7] PREPROCESSING SUMMARY")
print("-" * 50)

for key, value in summary.items():
    if key != "model_features":
        print(f"{key}: {value}")

print("\n[8] SAVED FILES")
print("-" * 50)

print("models/scaler.joblib")
print("outputs/preprocessed_data.npz")
print("outputs/test_transactions.csv")
print("reports/preprocessing_report.json")

print("\n[SUCCESS] PREPROCESSING COMPLETED!")
print("=" * 65)
