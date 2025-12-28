Loan Approval Prediction System
===============================

This project is a machine learning–based Loan Approval Prediction system.
It predicts whether a loan application will be Approved or Rejected based
on applicant and loan-related features.

The model is trained using classical machine learning techniques
(Random Forest / XGBoost) and deployed using a Streamlit web application.

--------------------------------------------------
Project Overview
--------------------------------------------------
Loan approval is a real-world classification problem where decisions
depend on multiple financial and demographic factors. The goal of this
project is to build a reliable and interpretable ML model that can assist
in loan approval decisions.

Key objectives:
- Handle missing values correctly
- Encode categorical variables
- Train and evaluate non-linear ML models
- Deploy the trained model with a user-friendly UI

--------------------------------------------------
Tech Stack
--------------------------------------------------
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Git & GitHub

--------------------------------------------------
Machine Learning Details
--------------------------------------------------
Models Used:
- Random Forest Classifier
- XGBoost Classifier

Evaluation Metrics:
- Confusion Matrix
- Precision, Recall, F1-score
- ROC-AUC Score

Why Random Forest / XGBoost:
- Handles non-linear decision boundaries
- Works well with mixed feature types
- Robust to outliers and noise
- Suitable for real-world tabular data

--------------------------------------------------
Features Used
--------------------------------------------------
Categorical Features:
- Gender
- Married
- Dependents
- Education
- Self Employed
- Property Area

Numerical Features:
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History

Missing values are handled explicitly, and one-hot encoding is applied
to categorical variables.

--------------------------------------------------
Project Structure
--------------------------------------------------
app.py                -> Streamlit application
main.py               -> Model loading and prediction logic
model.pkl             -> Trained ML model
train_columns.pkl     -> Feature columns used during training
loan-approval.ipynb   -> Model training & experimentation notebook
requirements.txt      -> Project dependencies
README.txt            -> Project documentation

--------------------------------------------------
How to Run the Project
--------------------------------------------------
1. Install dependencies:
   pip install -r requirements.txt

2. Run the Streamlit app:
   streamlit run app.py

3. Open browser and go to:
   http://localhost:8501

--------------------------------------------------
Output
--------------------------------------------------
The application takes user input through a form and displays:
- Loan Approval / Rejection result
- Probability score of approval

--------------------------------------------------
Future Improvements
--------------------------------------------------
- Threshold tuning based on business risk
- SHAP-based feature explainability
- Deployment on Streamlit Cloud
- Integration with FastAPI backend
- Model monitoring and logging

--------------------------------------------------
Author
--------------------------------------------------
Developed as a machine learning portfolio project to demonstrate
strong fundamentals in data preprocessing, model building, evaluation,
and deployment.
