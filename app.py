import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Load trained model and threshold
saved_model = joblib.load("credit_risk_extra_trees.pkl")

if isinstance(saved_model, dict):
    model = saved_model["model"]
    threshold = saved_model.get("threshold", 0.5)
else:
    model = saved_model
    threshold = 0.5
    
st.title("Credit Risk Prediction System")
st.write("Predict the probability of loan default.")

st.success("Model loaded successfully!")

st.header("Enter Borrower Details")

with st.form("credit_risk_form"):

    person_age = st.number_input(
        "Age", min_value=18, max_value=100, value=25
    )

    person_income = st.number_input(
        "Annual Income (₹)", min_value=0, value=500000
    )

    person_home_ownership = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )

    person_emp_length = st.number_input(
        "Employment Length (years)",
        min_value=0.0, max_value=60.0, value=2.0
    )

    loan_intent = st.selectbox(
        "Loan Intent",
        [
            "PERSONAL", "EDUCATION", "MEDICAL",
            "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
        ]
    )

    loan_grade = st.selectbox(
        "Loan Grade", ["A", "B", "C", "D", "E", "F", "G"]
    )

    loan_amnt = st.number_input(
        "Loan Amount (₹)", min_value=500, value=100000
    )

    loan_int_rate = st.number_input(
        "Interest Rate (%)", min_value=0.0, max_value=100.0, value=10.0
    )

    loan_percent_income = st.number_input(
        "Loan as a proportion of income",
        min_value=0.0, max_value=1.0, value=0.20
    )

    cb_person_default_on_file = st.selectbox(
        "Previous Default on File", ["N", "Y"]
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)",
        min_value=0, max_value=60, value=3
    )

    submitted = st.form_submit_button("Predict Credit Risk")


if submitted:

    borrower = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length
    }])

    probability = model.predict_proba(borrower)[0, 1]

    prediction = int(probability >= threshold)

    st.subheader("Prediction Result")
    st.metric("Default Probability", f"{probability * 100:.2f}%")
    st.write("### Default Probability Indicator")
    st.progress(float(probability))
    


    if probability >= threshold:
        st.error("High Credit Risk — Default Risk")
    else:
        st.success("Lower Credit Risk — Low Default Risk")
    st.write(
        "This prediction is based on the trained machine-learning model "
        "and should not be treated as a final lending decision."
    )
    st.write("---")
    st.header("Model Performance")
    
    col1, col2, col3 = st.columns(3)
    st.metric("Accuracy", "81.47%")
    st.metric("Precision", "55.49%")
    st.metric("Recall", "77.29%")
    st.metric("F1 Score", "64.60%")
    st.metric("ROC-AUC", "87.40%")
    
    
    