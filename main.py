import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib


model = joblib.load("modal.pkl")
train_columns = joblib.load("train_columns.pkl")

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

st.title("🏦 Loan Approval Prediction System")
st.write("Predict whether a loan will be **Approved or Rejected** using Machine Learning.")


st.header("📋 Applicant Information")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_amount_term = st.number_input("Loan Amount Term (months)", value=360)
credit_history = st.selectbox("Credit History", ["Yes", "No"])

# -------------------------------
# Prepare input dataframe
# -------------------------------
if st.button("🔮 Predict Loan Status"):
    
    credit_history_value = 1 if credit_history == "Yes" else 0

    user_data = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "Property_Area": property_area,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history_value,
        "Credit_history_missing": 0,
        "LoanAmount_Missing": 0
    }

    user_df = pd.DataFrame([user_data])

  
    user_df = pd.get_dummies(user_df)

    
    user_df = user_df.reindex(columns=train_columns, fill_value=0)

   
    prediction = model.predict(user_df)[0]
    probability = model.predict_proba(user_df)[0][1]

   
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"✅ Loan Approved (Probability: {probability:.2f})")
    else:
        st.error(f"❌ Loan Rejected (Probability: {probability:.2f})")
