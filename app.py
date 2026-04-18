import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Employee AI Dashboard", layout="wide")

# =========================
# DARK UI STYLE
# =========================
st.markdown("""
<style>
body {background-color: #0E1117;}
.block-container {padding-top: 2rem;}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL + DATA
# =========================
model = joblib.load("models/model.pkl")
df_sample = pd.read_csv("data/employee_data.csv").drop(columns=["PerformanceRating"])

# =========================
# CREATE FULL INPUT
# =========================
def create_full_input(user_input):
    base = df_sample.iloc[0].copy()
    for k, v in user_input.items():
        base[k] = v
    return pd.DataFrame([base])

# =========================
# PREDICTION CARD
# =========================
def show_prediction(pred):
    colors = {
        "High": "#28a745",
        "Medium": "#ffc107",
        "Low": "#dc3545"
    }
    st.markdown(f"""
    <div style="padding:20px;border-radius:12px;
    background-color:{colors[pred]}22;">
    <h2 style="color:{colors[pred]};">
    🎯 {pred} Performance
    </h2>
    </div>
    """, unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================
mode = st.sidebar.radio("Choose Mode", [
    "Single Prediction",
    "Batch Prediction",
    "Analytics Dashboard"
])

# =========================
# SINGLE PREDICTION
# =========================
if mode == "Single Prediction":

    st.title("🤖 AI Employee Performance Predictor")

    col1, col2 = st.columns(2)

    with col1:
        Age = st.slider("Age", 18, 60, 30)
        MonthlyIncome = st.number_input("Monthly Income", 1000, 200000, 50000)
        YearsAtCompany = st.slider("Years At Company", 0, 40, 5)

    with col2:
        JobLevel = st.slider("Job Level", 1, 5, 2)
        WorkLifeBalance = st.slider("Work-Life Balance", 1, 4, 3)
        TrainingTimesLastYear = st.slider("Training Times", 0, 10, 2)

    JobRole = st.selectbox("Job Role", ["Manager", "Sales Executive", "Research Scientist"])
    OverTime = st.selectbox("OverTime", ["Yes", "No"])

    if st.button("🔮 Predict"):

        user_data = {
            "Age": Age,
            "MonthlyIncome": MonthlyIncome,
            "YearsAtCompany": YearsAtCompany,
            "JobLevel": JobLevel,
            "WorkLifeBalance": WorkLifeBalance,
            "TrainingTimesLastYear": TrainingTimesLastYear,
            "JobRole": JobRole,
            "OverTime": OverTime
        }

        full_data = create_full_input(user_data)
        prediction = model.predict(full_data)[0]

        show_prediction(prediction)

        # =========================
        # SHAP (FIXED)
        # =========================
        st.subheader("🔍 Why this prediction?")

        try:
            preprocessor = model.named_steps["preprocessor"]
            rf_model = model.named_steps["model"]

            X_transformed = preprocessor.transform(full_data)

            explainer = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(X_transformed)

            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, X_transformed, show=False)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"SHAP Error: {e}")

# =========================
# BATCH PREDICTION
# =========================
elif mode == "Batch Prediction":

    st.title("📂 Batch Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)

        st.dataframe(df.head(), use_container_width=True)

        predictions = model.predict(df)
        df["Prediction"] = predictions

        st.subheader("🎯 Results")

        # Highlight Prediction Column
        def highlight_prediction(val):
            if val == "High":
                return "background-color: #28a745; color: white;"
            elif val == "Medium":
                return "background-color: #ffc107; color: black;"
            else:
                return "background-color: #dc3545; color: white;"

        styled_df = df.style.map(highlight_prediction, subset=["Prediction"])
        st.dataframe(styled_df, use_container_width=True)

        # =========================
        # SIDE-BY-SIDE GRAPHS
        # =========================
        col1, col2 = st.columns(2)

        with col1:
            st.write("### 📊 Performance Distribution")

            counts = df["Prediction"].value_counts()
            colors = ["#28a745", "#ffc107", "#dc3545"]

            fig, ax = plt.subplots()
            counts.plot(kind="bar", color=colors, ax=ax)
            ax.set_title("Performance Breakdown")
            st.pyplot(fig)

        with col2:
            st.write("### 💰 Salary Distribution")

            fig, ax = plt.subplots()
            df["MonthlyIncome"].hist(ax=ax, bins=10)
            ax.set_title("Salary Spread")
            st.pyplot(fig)

        # Download
        csv = df.to_csv(index=False).encode()
        st.download_button("📥 Download Results", csv, "predictions.csv")

# =========================
# ANALYTICS DASHBOARD
# =========================
elif mode == "Analytics Dashboard":

    st.title("📊 HR Analytics Dashboard")

    file = st.file_uploader("Upload dataset", type=["csv"])

    if file:
        df = pd.read_csv(file)

        st.dataframe(df.head(), use_container_width=True)

        col1, col2 = st.columns(2)

        # Age Distribution
        with col1:
            fig, ax = plt.subplots()
            ax.hist(df["Age"], bins=10)
            ax.set_title("Age Distribution")
            st.pyplot(fig)

        # Attrition (FIXED)
        with col2:
            if "Attrition" in df.columns:
                fig, ax = plt.subplots()
                df["Attrition"].value_counts().plot(kind="bar", ax=ax)
                ax.set_title("Attrition Count")
                st.pyplot(fig)

        # =========================
        # CLEAN HEATMAP
        # =========================
        st.subheader("🔥 Top Feature Correlation")

        numeric_df = df.select_dtypes(include=["number"])
        corr = numeric_df.corr().abs()

        top = corr.sum().sort_values(ascending=False).head(10).index
        corr_subset = numeric_df[top].corr()

        fig, ax = plt.subplots(figsize=(8,5))
        sns.heatmap(corr_subset, annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("🚀 ML Pipeline + SHAP Explainability + Streamlit Dashboard")