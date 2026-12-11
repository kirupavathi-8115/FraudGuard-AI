
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from autoencoder import FraudAutoencoder


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "preprocessed_data.npz"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 2048
THRESHOLD_PERCENTILE = 99.5

RANDOM_STATE = 42

print("=" * 70)
print("          FRAUDGUARD AI - MODEL EVALUATION")
print("=" * 70)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n[1] Loading test data...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]
y_test = data["y_test"]

input_dim = X_train.shape[1]

print(f"Test samples: {len(X_test):,}")
print(f"Test fraud cases: {int(y_test.sum()):,}")
print(f"Test normal cases: {int((y_test == 0).sum()):,}")

# Test labels are used only for evaluation.
# They are not used to train or calibrate models.


# --------------------------------------------------
# 3. EVALUATION FUNCTION
# --------------------------------------------------

results = {}
prediction_data = pd.DataFrame({
    "actual_class": y_test
})


def evaluate_model(name, anomaly_scores, threshold):

    predictions = (
        anomaly_scores > threshold
    ).astype(int)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    pr_auc = average_precision_score(
        y_test, anomaly_scores
    )

    roc_auc = roc_auc_score(
        y_test, anomaly_scores
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results[name] = {
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "fraud_detected": int(tp),
        "total_fraud": int(y_test.sum()),
        "flagged_transactions": int(predictions.sum())
    }

    prediction_data[f"{name}_score"] = anomaly_scores
    prediction_data[f"{name}_prediction"] = predictions

    print(f"\n{name.upper()} RESULTS")
    print("-" * 50)

    for key, value in results[name].items():
        print(f"{key}: {value}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Fraud"],
            zero_division=0
        )
    )


# --------------------------------------------------
# 4. AUTOENCODER EVALUATION
# --------------------------------------------------

print("\n[2] Evaluating Autoencoder...")

model = FraudAutoencoder(input_dim=input_dim)

checkpoint = torch.load(
    MODEL_DIR / "autoencoder.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

X_test_tensor = torch.from_numpy(X_test)

autoencoder_scores = []

with torch.no_grad():

    for start in range(0, len(X_test_tensor), BATCH_SIZE):

        batch = X_test_tensor[
            start:start + BATCH_SIZE
        ]

        reconstructed = model(batch)

        errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=1
        )

        autoencoder_scores.extend(
            errors.numpy()
        )

autoencoder_scores = np.asarray(autoencoder_scores)

with open(
    MODEL_DIR / "threshold.json",
    encoding="utf-8"
) as file:
    threshold_config = json.load(file)

autoencoder_threshold = threshold_config["threshold"]

evaluate_model(
    "Autoencoder",
    autoencoder_scores,
    autoencoder_threshold
)


# --------------------------------------------------
# 5. ISOLATION FOREST
# --------------------------------------------------

print("\n[3] Training Isolation Forest...")

start_time = time.time()

isolation_model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

isolation_model.fit(X_train)

print(
    f"Isolation Forest trained in "
    f"{time.time() - start_time:.2f} seconds."
)

# More negative scores indicate more anomalous samples.
isolation_validation_scores = -isolation_model.score_samples(
    data["X_validation"]
)

isolation_threshold = float(
    np.percentile(
        isolation_validation_scores,
        THRESHOLD_PERCENTILE
    )
)

isolation_test_scores = -isolation_model.score_samples(
    X_test
)

evaluate_model(
    "Isolation Forest",
    isolation_test_scores,
    isolation_threshold
)

joblib.dump(
    isolation_model,
    MODEL_DIR / "isolation_forest.joblib"
)


# --------------------------------------------------
# 6. ONE-CLASS SVM
# --------------------------------------------------

print("\n[4] Training One-Class SVM...")

start_time = time.time()

# Use a reproducible normal-only training subset
rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(8000, len(X_train))

sample_indices = rng.choice(
    len(X_train),
    size=sample_size,
    replace=False
)

X_svm_train = X_train[sample_indices]

svm_model = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=0.005,
    cache_size=512
)

svm_model.fit(X_svm_train)

print(
    f"One-Class SVM trained in "
    f"{time.time() - start_time:.2f} seconds."
)

# Negative decision scores indicate more anomalous samples.
svm_validation_scores = -svm_model.decision_function(
    data["X_validation"]
).ravel()

svm_threshold = float(
    np.percentile(
        svm_validation_scores,
        THRESHOLD_PERCENTILE
    )
)

svm_test_scores = -svm_model.decision_function(
    X_test
).ravel()

evaluate_model(
    "One-Class SVM",
    svm_test_scores,
    svm_threshold
)

joblib.dump(
    svm_model,
    MODEL_DIR / "one_class_svm.joblib"
)


# --------------------------------------------------
# 7. SAVE MODEL COMPARISON
# --------------------------------------------------

print("\n[5] Generating model comparison...")

comparison = pd.DataFrame(results).T

comparison = comparison.sort_values(
    by="pr_auc",
    ascending=False
)

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv"
)

with open(
    REPORT_DIR / "evaluation_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# --------------------------------------------------
# 8. SAVE TRANSACTION PREDICTIONS
# --------------------------------------------------

prediction_data.to_csv(
    OUTPUT_DIR / "model_predictions.csv",
    index=False
)


# --------------------------------------------------
# 9. FINAL COMPARISON
# --------------------------------------------------

print("\n" + "=" * 70)
print("                 MODEL COMPARISON")
print("=" * 70)

print(
    comparison[
        ["precision", "recall", "f1_score", "pr_auc", "roc_auc"]
    ].round(4).to_string()
)

best_model = comparison["pr_auc"].idxmax()

print("\nBest model by PR-AUC:", best_model)

print("\nSaved files:")
print("models/isolation_forest.joblib")
print("models/one_class_svm.joblib")
print("reports/model_comparison.csv")
print("reports/evaluation_results.json")
print("outputs/model_predictions.csv")

print("\n[SUCCESS] MODEL EVALUATION COMPLETED!")
print("=" * 70)
