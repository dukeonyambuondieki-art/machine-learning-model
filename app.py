"""
app.py — Streamlit deployment of the stroke prediction model.

Run locally:
    streamlit run app.py
"""

import json
import pandas as pd
import joblib
import streamlit as st

MODEL_PATH = "model.pkl"
COMPARISON_PATH = "comparison.json"

st.set_page_config(page_title="Stroke Prediction Dashboard", page_icon="🧠", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_comparison():
    with open(COMPARISON_PATH) as f:
        return json.load(f)


model = load_model()
comparison = load_comparison()
best_model_name = comparison["best_model"]
best_metrics = comparison["results"][best_model_name]

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🧠 Stroke")
    st.markdown("Prediction Dashboard")
    st.markdown("---")
    st.markdown("**Navigation**")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔮 Make Prediction", "📊 Model Performance", "📈 Feature Analysis", "📚 Documentation"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Powered by Machine Learning")
    st.caption("© 2026 Stroke Prediction System")

# ---------------- Home ----------------
if page == "🏠 Home":
    st.success("✅ Model trained and saved successfully!")

    st.markdown(
        """
        <div style="padding:2rem;border-radius:10px;
        background:linear-gradient(90deg,#6a7fdb,#a06ad6);text-align:center;">
        <h1 style="color:white;">🧠 Stroke Prediction System</h1>
        <p style="color:#eee;">AI-Powered Clinical Decision Support Tool</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎯 About This Tool")
        st.write(
            "This dashboard predicts the likelihood of stroke based on a "
            "patient's health and lifestyle information. Three models — "
            "Random Forest, XGBoost, and SVM — were trained and compared; "
            f"the best performer (**{best_model_name}**) powers the "
            "prediction below."
        )
        st.markdown("**Features:**")
        st.markdown(
            """
            - 🌲 Three models compared (Random Forest, XGBoost, SVM)
            - 📊 Interactive prediction interface
            - 📈 Model performance metrics
            - 🔬 Feature importance breakdown
            """
        )

    with col2:
        st.markdown("### 📊 Quick Stats")
        stats_df = pd.DataFrame({
            "Metric": ["Dataset Size", "Features", "Best Model", "Best Model ROC-AUC"],
            "Value": [
                f"{comparison['n_samples']} patients",
                f"{comparison['n_features']} clinical parameters",
                best_model_name,
                f"{best_metrics['ROC_AUC']:.2f}",
            ],
        })
        st.table(stats_df)

    st.markdown("### 🔬 Clinical Features Used")
    st.markdown(
        """
        - Age, Gender, Marital Status
        - Work Type, Residence Type
        - Hypertension, Heart Disease
        - Average Glucose Level, BMI
        - Smoking Status
        """
    )

# ---------------- Make Prediction ----------------
elif page == "🔮 Make Prediction":
    st.title("🔮 Make a Prediction")
    st.write("Enter patient details below to get a predicted stroke risk.")

    with st.form("patient_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=0, max_value=100, value=45)
            gender = st.selectbox("Gender", ["Male", "Female"])
            ever_married = st.selectbox("Ever Married", ["Yes", "No"])
            work_type = st.selectbox(
                "Work Type", ["Private", "Self-employed", "Govt_job", "children"]
            )
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])

        with col2:
            hypertension = st.selectbox("Hypertension", ["No", "Yes"])
            heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
            avg_glucose_level = st.number_input(
                "Average Glucose Level", min_value=40.0, max_value=300.0, value=100.0
            )
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=28.0)
            smoking_status = st.selectbox(
                "Smoking Status", ["never smoked", "formerly smoked", "smokes"]
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age,
            "hypertension": 1 if hypertension == "Yes" else 0,
            "heart_disease": 1 if heart_disease == "Yes" else 0,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "gender": gender,
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": residence_type,
            "smoking_status": smoking_status,
        }])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]  # P(stroke)

        st.subheader("Result")
        if prediction == 1:
            st.error(f"Predicted risk: **Stroke** (probability: {probability:.1%})")
        else:
            st.success(f"Predicted risk: **No Stroke** (probability of stroke: {probability:.1%})")

        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            "This tool is for educational/demo purposes only and is not a "
            "substitute for professional medical judgment."
        )

# ---------------- Model Performance ----------------
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")
    st.write("All three models were compared on a held-out test set. Metrics below.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Model", best_model_name)
    m2.metric("Accuracy", f"{best_metrics['Accuracy']:.1%}")
    m3.metric("ROC-AUC", f"{best_metrics['ROC_AUC']:.3f}")
    m4.metric("Recall", f"{best_metrics['Recall']:.1%}")

    st.markdown("### Full Comparison")
    rows = []
    for name, metrics in comparison["results"].items():
        rows.append({
            "Model": name + (" ⭐" if name == best_model_name else ""),
            "Accuracy": f"{metrics['Accuracy']:.3f}",
            "Precision": f"{metrics['Precision']:.3f}",
            "Recall": f"{metrics['Recall']:.3f}",
            "F1": f"{metrics['F1']:.3f}",
            "ROC-AUC": f"{metrics['ROC_AUC']:.3f}",
        })
    st.table(pd.DataFrame(rows))

    st.info(
        f"**{best_model_name}** was selected as the deployed model because it "
        "achieved the highest ROC-AUC, which balances the model's ability to "
        "correctly rank stroke risk across all classification thresholds — "
        "important given how imbalanced this dataset is (~7% stroke cases)."
    )

# ---------------- Feature Analysis ----------------
elif page == "📈 Feature Analysis":
    st.title("📈 Feature Analysis")
    st.write(f"Which features matter most to **{best_model_name}**'s predictions (by permutation importance).")

    fi_df = pd.DataFrame(comparison["feature_importance"], columns=["Feature", "Importance"])
    fi_df = fi_df.sort_values("Importance", ascending=True)
    st.bar_chart(fi_df.set_index("Feature"))

    st.caption(
        "Permutation importance measures how much the model's ROC-AUC drops "
        "when a feature's values are randomly shuffled — a bigger drop means "
        "the model relies on that feature more. This approach works "
        "consistently across all three model types (RF, XGBoost, SVM)."
    )

# ---------------- Documentation ----------------
elif page == "📚 Documentation":
    st.title("📚 Documentation")

    st.markdown("### How This Model Was Built")
    st.markdown(
        """
        1. **Data cleaning** — dropped the `id` column, removed duplicates,
           checked for missing values.
        2. **Preprocessing** — numeric features scaled with `StandardScaler`;
           categorical features one-hot encoded, bundled into a single
           `scikit-learn` `Pipeline` alongside the classifier.
        3. **Models compared** — Random Forest, XGBoost, and SVM (RBF
           kernel), each tuned via 5-fold `GridSearchCV` on ROC-AUC.
        4. **Selection** — the model with the highest test-set ROC-AUC was
           saved for deployment.
        5. **Evaluation** — held-out 20% test split, stratified by outcome.
        """
    )

    st.markdown("### Files in This Project")
    st.markdown(
        """
        - `train_model.py` — retrains and re-compares all three models
        - `app.py` — this dashboard
        - `model.pkl` — the saved, best-performing pipeline
        - `comparison.json` — metrics for all three models
        - `requirements.txt` — Python dependencies
        """
    )

    st.markdown("### Disclaimer")
    st.caption(
        "This tool is built for educational purposes as part of a machine "
        "learning assignment. It is not validated for clinical use and "
        "should not inform real medical decisions."
    )
