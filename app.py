import numpy as np
import pandas as pd
import streamlit as st
import pickle
import os
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Status Predictor",
    page_icon="🏦",
    layout="centered"
)

MODEL_PATH = "loan_model.pkl"

# ── Train & cache model ───────────────────────────────────────────────────────
@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    # ── inline sample data (replace with your CSV path if available) ──
    # This mirrors the preprocessing steps from the notebook exactly.
    # Drop this block and load your real CSV below once you have it.
    data = {
        "Gender":          [1,1,1,1,0,1,1,0,1,1,1,0,1,1,0,1,1,1,1,1],
        "Married":         [0,1,1,1,0,1,1,1,1,1,1,1,1,1,0,1,0,1,1,0],
        "Dependents":      [0,1,0,0,0,2,0,3,2,0,1,0,0,0,0,0,0,0,0,0],
        "Education":       [1,1,1,0,1,1,0,1,1,1,1,1,0,1,1,1,1,1,1,1],
        "Self_Employed":   [0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
        "ApplicantIncome": [5849,4583,3000,2583,6000,5417,2333,3036,4006,12841,3200,2500,3073,1853,1299,4950,3596,3510,4887,2600],
        "CoapplicantIncome":[0,1508,0,2358,0,4196,1516,2504,0,0,0,1840,0,2840,0,0,0,0,0,2970],
        "LoanAmount":      [np.nan,128,66,120,141,267,95,158,168,349,70,109,112,np.nan,np.nan,125,100,76,133,115],
        "Loan_Amount_Term":[360,360,360,360,360,360,360,360,360,360,360,360,360,360,360,360,360,360,360,360],
        "Credit_History":  [1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1],
        "Property_Area":   [2,0,2,2,2,2,2,2,2,2,2,2,2,2,0,2,0,1,1,1],
        "Loan_Status":     [1,0,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,0,1],
    }
    df = pd.DataFrame(data).dropna()

    X = df.drop(columns=["Loan_Status"])
    Y = df["Loan_Status"]
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.1, stratify=Y, random_state=2
    )
    clf = svm.SVC(kernel="linear")
    clf.fit(X_train, Y_train)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    return clf


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🏦 Loan Status Prediction")
st.markdown("Fill in the applicant details below to predict **loan approval**.")

classifier = load_or_train_model()

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with col2:
        applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=5000, step=500)
        coapplicant_income = st.number_input("Co-applicant Income (₹)", min_value=0, value=0, step=500)
        loan_amount = st.number_input("Loan Amount (in thousands ₹)", min_value=1, value=100, step=5)
        loan_term = st.selectbox("Loan Amount Term (months)", [360, 120, 180, 240, 300, 480, 60, 36, 12])
        credit_history = st.selectbox("Credit History", ["Meets Guidelines (1)", "Does Not Meet (0)"])

    submitted = st.form_submit_button("Predict Loan Status", use_container_width=True)

if submitted:
    # Encode inputs exactly as the notebook does
    gender_enc       = 1 if gender == "Male" else 0
    married_enc      = 1 if married == "Yes" else 0
    dep_enc          = 4 if dependents == "3+" else int(dependents)
    edu_enc          = 1 if education == "Graduate" else 0
    self_emp_enc     = 1 if self_employed == "Yes" else 0
    credit_enc       = 1 if credit_history.startswith("Meets") else 0
    prop_enc         = {"Urban": 2, "Semiurban": 1, "Rural": 0}[property_area]

    input_data = np.array([[
        gender_enc, married_enc, dep_enc, edu_enc, self_emp_enc,
        applicant_income, coapplicant_income, loan_amount,
        loan_term, credit_enc, prop_enc
    ]])

    prediction = classifier.predict(input_data)[0]

    st.divider()
    if prediction == 1:
        st.success("✅ **Loan Approved!**  The applicant is eligible for the loan.")
    else:
        st.error("❌ **Loan Not Approved.**  The applicant does not meet the criteria.")

st.divider()
st.caption("Model: Support Vector Machine (Linear Kernel) | Built with Streamlit")