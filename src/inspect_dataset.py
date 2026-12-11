
from pathlib import Path
import pandas as pd

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "creditcard.csv"
REPORT_PATH = BASE_DIR / "reports" / "dataset_profile.txt"

print("=" * 65)
print("             FRAUDGUARD AI - DATASET INSPECTION")
print("=" * 65)

# Check whether the dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}"
    )

print("\n[1] Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("[SUCCESS] Dataset loaded successfully.")

# Dataset dimensions
rows, columns = df.shape

# Check expected columns
expected_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount", "Class"]
)

missing_columns = [
    col for col in expected_columns
    if col not in df.columns
]

# Basic statistics
missing_values = int(df.isnull().sum().sum())
duplicate_rows = int(df.duplicated().sum())

class_counts = df["Class"].value_counts().sort_index()

normal_count = int(class_counts.get(0, 0))
fraud_count = int(class_counts.get(1, 0))

fraud_percentage = (
    fraud_count / rows * 100 if rows else 0
)

# Generate dataset profile
profile = []

profile.append("FRAUDGUARD AI - DATASET PROFILE")
profile.append("=" * 50)

profile.append(f"Total transactions: {rows:,}")
profile.append(f"Total features: {columns}")
profile.append(f"Normal transactions: {normal_count:,}")
profile.append(f"Fraud transactions: {fraud_count:,}")
profile.append(f"Fraud percentage: {fraud_percentage:.4f}%")

profile.append(f"Missing values: {missing_values:,}")
profile.append(f"Duplicate rows: {duplicate_rows:,}")

profile.append(f"Missing expected columns: {missing_columns}")

profile.append("\nCOLUMN INFORMATION")
profile.append("-" * 50)
profile.append(str(df.dtypes))

profile.append("\nSTATISTICAL SUMMARY")
profile.append("-" * 50)
profile.append(str(df.describe().round(3).T))

report_text = "\n".join(profile)

print("\n[2] DATASET OVERVIEW")
print("-" * 50)
print(f"Total transactions : {rows:,}")
print(f"Total columns      : {columns}")
print(f"Normal transactions: {normal_count:,}")
print(f"Fraud transactions : {fraud_count:,}")
print(f"Fraud percentage  : {fraud_percentage:.4f}%")

print(f"\nMissing values     : {missing_values:,}")
print(f"Duplicate rows     : {duplicate_rows:,}")

print("\n[3] COLUMN VALIDATION")

if missing_columns:
    print("[WARNING] Some expected columns are missing:")
    print(missing_columns)
else:
    print("[SUCCESS] All expected columns are present.")

print("\n[4] SAVING DATASET REPORT")

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(report_text, encoding="utf-8")

print(f"[SUCCESS] Report saved at: {REPORT_PATH}")

print("\n" + "=" * 65)
print("             DATASET INSPECTION COMPLETED")
print("=" * 65)
