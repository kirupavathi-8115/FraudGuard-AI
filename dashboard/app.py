
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# MODEL ARCHITECTURE
# --------------------------------------------------
class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim=30):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 24),
            nn.ReLU(),
            nn.Linear(24, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    predictions = pd.read_csv(
        OUTPUTS / "model_predictions.csv"
    )

    comparison = pd.read_csv(
        REPORTS / "model_comparison.csv"
    )

    history = pd.read_csv(
        REPORTS / "training_history.csv"
    )

    transactions = pd.read_csv(
        OUTPUTS / "test_transactions.csv"
    )

    # Restore model names saved as the CSV index
    comparison = comparison.rename(columns={
        "Unnamed: 0": "Model",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1",
        "pr_auc": "PR_AUC",
        "roc_auc": "ROC_AUC"
    })

    return predictions, comparison, history, transactions


@st.cache_resource
def load_engine():
    device = torch.device("cpu")

    model = FraudAutoencoder(input_dim=30)

    state_dict = torch.load(
        MODELS / "autoencoder.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    scaler = joblib.load(MODELS / "scaler.joblib")

    with open(MODELS / "threshold.json", "r") as f:
        threshold_data = json.load(f)

    threshold = float(threshold_data["threshold"])

    return model, scaler, threshold



# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #080d18;
    color: #e8edf7;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #243147;
}

[data-testid="stMetric"] {
    background: #111c2e;
    border: 1px solid #26364e;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #f3f6fc;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
}

.hero {
    padding: 26px 28px;
    border: 1px solid #263b57;
    border-radius: 18px;
    background: linear-gradient(120deg, #13243b, #101827 65%, #102d36);
    margin-bottom: 24px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    font-weight: 700;
    color: #f4f7ff;
}

.hero-subtitle {
    color: #9aabc2;
    font-size: 14px;
}

.section-label {
    color: #8ba3c2;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
}

.status-pill {
    display: inline-block;
    color: #75e5b0;
    background: #12372f;
    border: 1px solid #23634e;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #365477;
    background: #183454;
    color: white;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button:hover {
    border-color: #59b7d7;
    background: #21486c;
    color: white;
}

hr {
    border-color: #26364e;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD FILES SAFELY
# --------------------------------------------------
try:
    predictions, comparison, history, transactions = load_data()
    model, scaler, threshold = load_engine()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info(
        "Please ensure the training and evaluation scripts "
        "have completed successfully."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.markdown("## 🛡️ FraudGuard AI")
st.sidebar.caption("INTELLIGENT FRAUD MONITORING")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Dashboard",
        "Fraud Detection",
        "Transaction Investigation",
        "Model Comparison",
        "Transaction Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.markdown(
    '<span class="status-pill">● MODEL ONLINE</span>',
    unsafe_allow_html=True
)
st.sidebar.caption("Autoencoder anomaly engine")
st.sidebar.caption("Unsupervised learning pipeline")
st.sidebar.markdown("---")
st.sidebar.caption("FraudGuard AI | 2026")


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="section-label">AI-POWERED FINANCIAL SECURITY</div>
    <div class="hero-title">FraudGuard AI</div>
    <div class="hero-subtitle">
        Intelligent transaction monitoring, anomaly detection
        and fraud investigation.
    </div>
</div>
""", unsafe_allow_html=True)



# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------
if "actual_class" not in predictions.columns:
    st.error("Actual class column is missing from prediction data.")
    st.stop()

if "Autoencoder_prediction" not in predictions.columns:
    st.error("Autoencoder prediction column is missing.")
    st.stop()

# Convert the wide prediction format into the dashboard format
auto = pd.DataFrame({
    "Actual": predictions["actual_class"].astype(int),
    "Predicted": predictions["Autoencoder_prediction"].astype(int),
    "Anomaly_Score": predictions["Autoencoder_score"].astype(float)
})

total = len(auto)
fraud_actual = int(auto["Actual"].sum())

fraud_detected = int(
    ((auto["Actual"] == 1) & (auto["Predicted"] == 1)).sum()
)

false_alerts = int(
    ((auto["Actual"] == 0) & (auto["Predicted"] == 1)).sum()
)

missed = int(
    ((auto["Actual"] == 1) & (auto["Predicted"] == 0)).sum()
)

accuracy = float(
    (auto["Actual"] == auto["Predicted"]).mean() * 100
)

recall = (
    fraud_detected / fraud_actual * 100
    if fraud_actual else 0
)

PLOT_LAYOUT = dict(
    paper_bgcolor="#111c2e",
    plot_bgcolor="#111c2e",
    font=dict(color="#dce6f4"),
    margin=dict(l=20, r=20, t=45, b=20)
)

# Plotly theme
PLOT_LAYOUT = dict(
    paper_bgcolor="#111c2e",
    plot_bgcolor="#111c2e",
    font=dict(color="#dce6f4"),
    margin=dict(l=20, r=20, t=45, b=20)
)


# ==================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ==================================================
if page == "Executive Dashboard":

    st.markdown("### Executive Overview")
    st.caption(
        "Performance overview from the held-out test dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Transactions Analysed", f"{total:,}")
    c2.metric("Actual Fraud Cases", f"{fraud_actual:,}")
    c3.metric("Fraud Detected", f"{fraud_detected:,}")
    c4.metric("Detection Recall", f"{recall:.2f}%")

    st.markdown("---")
    st.markdown("### Detection Performance")

    left, right = st.columns([1.3, 1])

    with left:
        confusion = go.Figure(
            data=go.Heatmap(
                z=[
                    [
                        int(((auto["Actual"] == 0) & (auto["Predicted"] == 0)).sum()),
                        false_alerts
                    ],
                    [
                        missed,
                        fraud_detected
                    ]
                ],
                x=["Predicted Normal", "Predicted Fraud"],
                y=["Actual Normal", "Actual Fraud"],
                colorscale=[
                    [0, "#14243a"],
                    [0.5, "#176b72"],
                    [1, "#27b88b"]
                ],
                text=[
                    [
                        int(((auto["Actual"] == 0) & (auto["Predicted"] == 0)).sum()),
                        false_alerts
                    ],
                    [missed, fraud_detected]
                ],
                texttemplate="%{text}",
                showscale=False
            )
        )
        confusion.update_layout(
            title="Confusion Matrix",
            **PLOT_LAYOUT
        )
        st.plotly_chart(confusion, use_container_width=True)

    with right:
        donut = go.Figure(
            data=[
                go.Pie(
                    labels=[
                        "Fraud Detected",
                        "Fraud Missed"
                    ],
                    values=[fraud_detected, missed],
                    hole=0.65,
                    marker=dict(
                        colors=["#28c997", "#f06b73"]
                    )
                )
            ]
        )
        donut.update_layout(
            title="Fraud Detection Coverage",
            **PLOT_LAYOUT
        )
        st.plotly_chart(donut, use_container_width=True)

    st.markdown("### Operational Indicators")

    a, b, c = st.columns(3)
    a.metric("False Alerts", f"{false_alerts:,}")
    b.metric("Missed Fraud", f"{missed:,}")
    c.metric("Overall Accuracy", f"{accuracy:.3f}%")

    st.info(
        "The detection engine is trained on normal transactions only. "
        "Ground-truth labels are used here only to evaluate performance."
    )


# ==================================================
# PAGE 2: FRAUD DETECTION
# ==================================================
elif page == "Fraud Detection":

    st.markdown("### Transaction Risk Assessment")
    st.caption(
        "Submit a transaction with the 30 dataset features "
        "to receive an anomaly assessment."
    )

    feature_names = list(scaler.feature_names_in_)

    st.warning(
        "The dataset uses anonymised V1–V28 features. "
        "For a meaningful prediction, provide values in the "
        "same feature format and scale as the original dataset."
    )

    with st.form("transaction_form"):
        st.markdown("#### Transaction details")

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

        time_value = st.number_input(
            "Time",
            min_value=0.0,
            value=0.0,
            step=1.0
        )

        st.markdown("#### Anonymised transaction features")

        feature_values = {}
        cols = st.columns(3)

        for i, feature in enumerate(feature_names):
            if feature in ["Amount", "Time"]:
                continue

            with cols[i % 3]:
                feature_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.6f",
                    key=f"input_{feature}"
                )

        submitted = st.form_submit_button(
            "Analyse Transaction",
            use_container_width=True
        )

    if submitted:
        row = {
            "Time": time_value,
            "Amount": amount,
            **feature_values
        }

        input_df = pd.DataFrame(
            [[row[name] for name in feature_names]],
            columns=feature_names
        )

        scaled = scaler.transform(input_df).astype(np.float32)

        with torch.no_grad():
            x = torch.tensor(scaled, dtype=torch.float32)
            reconstructed = model(x).numpy()

        errors = np.square(scaled - reconstructed)
        score = float(errors.mean())

        st.markdown("---")
        st.markdown("### Assessment Result")

        col1, col2 = st.columns(2)

        if score > threshold:
            col1.error("⚠️ HIGH ANOMALY")
            col2.metric("Anomaly Score", f"{score:.6f}")
            st.error(
                "This transaction exceeds the learned normal "
                "transaction threshold. It should be investigated."
            )
        else:
            col1.success("NORMAL PATTERN")
            col2.metric("Anomaly Score", f"{score:.6f}")
            st.success(
                "This transaction is within the learned normal "
                "reconstruction-error threshold."
            )

        st.metric("Detection Threshold", f"{threshold:.6f}")

        top_indices = np.argsort(errors[0])[::-1][:10]
        explanation = pd.DataFrame({
            "Feature": [feature_names[i] for i in top_indices],
            "Reconstruction Error": [
                float(errors[0][i]) for i in top_indices
            ]
        })

        fig = px.bar(
            explanation,
            x="Reconstruction Error",
            y="Feature",
            orientation="h",
            title="Top Contributing Features",
            color="Reconstruction Error",
            color_continuous_scale="Teal"
        )
        fig.update_layout(**PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Feature contributions indicate reconstruction differences, "
            "not proof of why a transaction is fraudulent."
        )


# ==================================================
# PAGE 3: TRANSACTION INVESTIGATION
# ==================================================
elif page == "Transaction Investigation":

    st.markdown("### Transaction Investigation")
    st.caption(
        "Inspect transactions flagged by the Autoencoder."
    )

    flagged = auto[auto["Predicted"] == 1].copy()

    st.metric("Flagged Transactions", f"{len(flagged):,}")

    if "Anomaly_Score" in flagged.columns:
        score_column = "Anomaly_Score"
    elif "Score" in flagged.columns:
        score_column = "Score"
    else:
        score_column = None

    if score_column:
        flagged = flagged.sort_values(
            score_column, ascending=False
        )

    st.dataframe(
        flagged.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Flagged Transactions",
        flagged.to_csv(index=False),
        file_name="fraudguard_flagged_transactions.csv",
        mime="text/csv"
    )


# ==================================================
# PAGE 4: MODEL COMPARISON
# ==================================================
elif page == "Model Comparison":

    st.markdown("### Model Comparison Laboratory")
    st.caption(
        "Benchmarking three unsupervised anomaly detection algorithms."
    )

    metric_columns = [
        "Precision",
        "Recall",
        "F1",
        "PR_AUC",
        "ROC_AUC"
    ]

    display_columns = [
        col for col in metric_columns
        if col in comparison.columns
    ]

    if not display_columns:
        st.warning(
            "Metric columns were not recognised. "
            "Please inspect reports/model_comparison.csv."
        )
    else:
        st.dataframe(
            comparison[["Model"] + display_columns],
            use_container_width=True,
            hide_index=True
        )

        chart_data = comparison.melt(
            id_vars="Model",
            value_vars=display_columns,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Algorithm Performance Benchmark",
            text_auto=".3f"
        )
        fig.update_layout(**PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.success(
        "The Autoencoder achieved the highest F1-score and PR-AUC "
        "in this evaluation."
    )


# ==================================================
# PAGE 5: TRANSACTION EXPLORER
# ==================================================
elif page == "Transaction Explorer":

    st.markdown("### Transaction Explorer")
    st.caption(
        "Search and filter the held-out transaction dataset."
    )

    explorer = transactions.copy()

    if "Class" in explorer.columns:
        filter_choice = st.selectbox(
            "Transaction category",
            [
                "All Transactions",
                "Normal Transactions",
                "Fraud Transactions"
            ]
        )

        if filter_choice == "Normal Transactions":
            explorer = explorer[explorer["Class"] == 0]
        elif filter_choice == "Fraud Transactions":
            explorer = explorer[explorer["Class"] == 1]

    if "Amount" in explorer.columns:
        min_amount = float(explorer["Amount"].min())
        max_amount = float(explorer["Amount"].max())

        amount_range = st.slider(
            "Amount range",
            min_value=min_amount,
            max_value=max_amount,
            value=(min_amount, max_amount)
        )

        explorer = explorer[
            explorer["Amount"].between(
                amount_range[0], amount_range[1]
            )
        ]

    st.metric("Matching Transactions", f"{len(explorer):,}")

    st.dataframe(
        explorer.head(1000),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Export Filtered Transactions",
        explorer.to_csv(index=False),
        file_name="fraudguard_transactions.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption(
    "FraudGuard AI | Unsupervised Learning | "
    "Autoencoder-based Anomaly Detection"
)
