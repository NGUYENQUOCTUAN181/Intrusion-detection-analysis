
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from modules.data_processor import prepare_data
from modules.signature_detector import detect_intrusions
from modules.anomaly_detector import run_anomaly_detection
from evaluation.evaluation import compare_detectors


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Intrusion Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# CUSTOM CSS
# =====================================================

# =====================================================
# CUSTOM CSS - LIGHT BLUE + WHITE
# =====================================================

st.markdown("""
<style>
/* Main application */
.stApp {
    background-color: #F3F7FC;
    color: #1E293B;
}

/* Main content */
section[data-testid="stMain"] {
    background-color: #F3F7FC;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E8F1FB;
    border-right: 1px solid #D5E3F2;
}

[data-testid="stSidebar"] * {
    color: #17365D;
}

/* Headings */
h1, h2, h3 {
    color: #17365D !important;
    font-weight: 700;
}

/* Paragraphs and labels */
p, label, .stMarkdown {
    color: #334155;
}

/* KPI cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE7F3;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(30, 64, 175, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #1769AA !important;
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    background-color: #2478C5;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
}

.stButton > button:hover {
    background-color: #155A96;
    color: #FFFFFF;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE7F3;
    border-radius: 10px;
}

/* Select boxes */
[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border-color: #CBD5E1;
}

/* Dividers */
hr {
    border-color: #D7E3F0;
}

/* Caption */
[data-testid="stCaptionContainer"] {
    color: #64748B;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #315B85;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #1769AA;
    border-bottom-color: #2478C5;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD AND RUN DETECTION PIPELINE
# =====================================================

@st.cache_data
def load_data():
    return prepare_data()


@st.cache_resource
def load_detection_results():
    (
        X_train,
        X_train_normal,
        X_test,
        y_train,
        y_test,
        test_metadata,
    ) = load_data()

    signature_results = detect_intrusions(X_test)

    anomaly_model, anomaly_results = run_anomaly_detection(
        X_train_normal,
        X_test,
    )

    evaluation_results = compare_detectors(
        y_test,
        signature_results["signature_prediction"],
        anomaly_results["anomaly_prediction"],
    )

    events = pd.concat(
        [
            test_metadata.reset_index(drop=True),
            X_test.reset_index(drop=True),
            signature_results.reset_index(drop=True),
            anomaly_results.reset_index(drop=True),
        ],
        axis=1,
    )

    events["actual_label"] = y_test.reset_index(drop=True)

    return {
        "X_test": X_test,
        "y_test": y_test,
        "signature": signature_results,
        "anomaly": anomaly_results,
        "evaluation": evaluation_results,
        "events": events,
    }


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🛡️ IDS MONITOR")
st.sidebar.caption("Intrusion Detection Analysis")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Detection Analysis",
        "Model Evaluation",
        "Suspicious Events",
        "Dataset Explorer",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Detection Engine")
st.sidebar.success("Signature-based: Online")
st.sidebar.success("Anomaly-based: Online")
st.sidebar.caption("Dataset: Synthetic Login Dataset")


# =====================================================
# INITIALIZE
# =====================================================

try:
    results = load_detection_results()

except Exception as error:
    st.error(f"Unable to initialize detection pipeline: {error}")
    st.stop()


events = results["events"]
evaluation = results["evaluation"]

total_records = len(events)
actual_attacks = int((events["actual_label"] == 1).sum())
actual_normal = int((events["actual_label"] == 0).sum())

signature_attacks = int(
    (events["signature_prediction"] == 1).sum()
)

anomaly_attacks = int(
    (events["anomaly_prediction"] == 1).sum()
)


# =====================================================
# HEADER
# =====================================================

st.title("🛡️ Intrusion Detection Monitoring")
st.caption(
    "Synthetic Login Intrusion Dataset | "
    "Signature-based Detection + Isolation Forest"
)

st.divider()


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":

    st.subheader("Security Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Test Logs", f"{total_records:,}")
    col2.metric("Normal Records", f"{actual_normal:,}")
    col3.metric("Actual Attack Records", f"{actual_attacks:,}")
    col4.metric(
        "Attack Ratio",
        f"{actual_attacks / total_records * 100:.1f}%"
    )

    st.divider()

    st.subheader("Detection Summary")

    col1, col2 = st.columns(2)

    col1.metric(
        "Signature Alerts",
        f"{signature_attacks:,}"
    )

    col2.metric(
        "Anomaly Alerts",
        f"{anomaly_attacks:,}"
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### Actual Dataset Distribution")

        distribution = pd.DataFrame({
            "Class": ["Normal", "Attack"],
            "Records": [actual_normal, actual_attacks],
        })

        fig, ax = plt.subplots()
        ax.pie(
            distribution["Records"],
            labels=distribution["Class"],
            autopct="%1.1f%%",
            startangle=90,
        )
        ax.set_title("Actual Test Labels")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Detector Alert Comparison")

        alert_data = pd.DataFrame({
            "Detector": ["Signature", "Anomaly"],
            "Alerts": [signature_attacks, anomaly_attacks],
        })

        st.bar_chart(
            alert_data.set_index("Detector")
        )

    st.divider()

    st.subheader("Recent Detection Events")

    st.dataframe(
        events[
            [
                "timestamp",
                "source_ip",
                "signature_prediction",
                "signature_reason",
                "anomaly_prediction",
                "anomaly_score",
            ]
        ].head(10),
        use_container_width=True,
        hide_index=True,
    )


# =====================================================
# DETECTION ANALYSIS
# =====================================================

elif page == "Detection Analysis":

    st.subheader("Detection Engine Analysis")

    tab1, tab2 = st.tabs([
        "Signature-based",
        "Anomaly-based",
    ])

    with tab1:

        st.markdown("### Rule-based Detection")

        st.metric(
            "Detected Attacks",
            f"{signature_attacks:,}"
        )

        st.dataframe(
            events[
                [
                    "source_ip",
                    "total_attempts",
                    "failed_attempts",
                    "successful_attempts",
                    "unique_accounts",
                    "signature_prediction",
                    "signature_reason",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with tab2:

        st.markdown("### Isolation Forest Detection")

        st.metric(
            "Detected Anomalies",
            f"{anomaly_attacks:,}"
        )

        st.dataframe(
            events[
                [
                    "source_ip",
                    "total_attempts",
                    "failed_attempts",
                    "successful_attempts",
                    "unique_accounts",
                    "anomaly_prediction",
                    "anomaly_score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


# =====================================================
# MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.subheader("Model Performance Evaluation")

    comparison = evaluation["comparison"].set_index("Detector")

    st.dataframe(
        comparison.style.format("{:.4f}"),
        use_container_width=True,
    )

    st.markdown("### Performance Metrics Comparison")

   
    fig, ax = plt.subplots(figsize=(10, 5))

    comparison.T.plot(
        kind="bar",
        ax=ax,
        color=["#2563EB", "#14B8A6"],
        width=0.75,
    )

    ax.set_title("Performance Metrics Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metrics")
    ax.set_ylim(0, 1.1)
    ax.legend(title="Detection Algorithm")
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig)
    plt.close(fig)


    st.divider()

    col1, col2 = st.columns(2)

    detector_options = {
        "Signature-based": evaluation["signature"],
        "Anomaly-based": evaluation["anomaly"],
    }

    with col1:
        st.markdown("### Signature Confusion Matrix")

        cm = detector_options[
            "Signature-based"
        ]["confusion_matrix"]

        fig, ax = plt.subplots()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"],
            ax=ax,
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("### Anomaly Confusion Matrix")

        cm = detector_options[
            "Anomaly-based"
        ]["confusion_matrix"]

        fig, ax = plt.subplots()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Oranges",
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"],
            ax=ax,
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "Evaluation uses the same test labels and test records "
        "for both detection algorithms."
    )


# =====================================================
# SUSPICIOUS EVENTS
# =====================================================

elif page == "Suspicious Events":

    st.subheader("Suspicious Login Events")

    attack_filter = st.selectbox(
        "Attack Type",
        [
            "All",
            "Brute Force",
            "Password Spraying",
            "Abnormal Login Behavior",
        ],
    )

    detector_filter = st.selectbox(
        "Detection Source",
        [
            "All",
            "Signature-based",
            "Anomaly-based",
        ],
    )

    filtered = events.copy()

    if attack_filter != "All":
        filtered = filtered[
            filtered["attack_type"] == attack_filter
        ]

    if detector_filter == "Signature-based":
        filtered = filtered[
            filtered["signature_prediction"] == 1
        ]

    elif detector_filter == "Anomaly-based":
        filtered = filtered[
            filtered["anomaly_prediction"] == 1
        ]

    else:
        filtered = filtered[
            (filtered["signature_prediction"] == 1)
            | (filtered["anomaly_prediction"] == 1)
        ]

    st.metric(
        "Matching Records",
        f"{len(filtered):,}"
    )

    st.dataframe(
        filtered[
            [
                "timestamp",
                "source_ip",
                "attack_type",
                "total_attempts",
                "failed_attempts",
                "unique_accounts",
                "signature_prediction",
                "signature_reason",
                "anomaly_prediction",
                "anomaly_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Note: Attack Type is ground-truth dataset metadata, "
        "not a detector prediction."
    )


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.subheader("Dataset Explorer")

    st.write("Test Dataset")
    st.dataframe(
        events,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.markdown("### Dataset Statistics")

    st.dataframe(
        events.describe(include="all").transpose(),
        use_container_width=True,
    )

    csv = events.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Detection Results CSV",
        data=csv,
        file_name="intrusion_detection_results.csv",
        mime="text/csv",
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Intrusion Detection Analysis | "
    "Academic Project | "
    "Signature-based + Isolation Forest"
)
