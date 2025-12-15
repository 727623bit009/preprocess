import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.preprocess import preprocess_data
from src.model import run_isolation_forest

st.set_page_config(page_title="B2B Anomaly Detection", layout="wide")
st.title("🔍 B2B Anomaly Detection & Quality Score Dashboard")

# Upload file
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, encoding="latin1")
    st.subheader("📄 Raw Data Preview")
    st.dataframe(df.head())

    with st.spinner("Processing & detecting anomalies..."):
        processed_df = preprocess_data(df)
        result_df = run_isolation_forest(processed_df)

    st.success("✅ Anomaly Detection Completed!")

    # Summary
    st.subheader("🚨 Anomaly Summary")
    st.write(result_df["anomaly_label"].value_counts())

    # Show anomalies
    st.subheader("📊 Anomalies Detected")
    st.dataframe(result_df[result_df["anomaly_label"] == "Anomaly"])

    # Quality score histogram
    st.subheader("📈 Quality Score Distribution")
    fig, ax = plt.subplots()
    ax.hist(result_df["quality_score"], bins=50, color="skyblue", edgecolor="black")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Number of Records")
    st.pyplot(fig)

    # Pie chart of anomalies vs normal
    st.subheader("📊 Anomaly vs Normal Pie Chart")
    counts = result_df["anomaly_label"].value_counts()
    fig2, ax2 = plt.subplots()
    ax2.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=["lightgreen", "salmon"])
    st.pyplot(fig2)

    # Download processed dataset with anomaly flag + quality score
    csv = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Clean Dataset with Anomaly Flag & Quality Score",
        data=csv,
        file_name="clean_anomaly_dataset.csv",
        mime="text/csv"
    )
