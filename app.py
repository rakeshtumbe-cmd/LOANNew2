import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

# Dataset
data = {
    "Income":[45,25,60,30,75,35,55,28,80,40,65,32,70,48,27,58],
    "CreditScore":[750,580,780,620,810,590,720,560,830,650,790,610,800,690,570,760],
    "LoanAmount":[200,300,250,350,300,250,200,400,350,220,280,330,290,240,380,260],
    "EmploymentYears":[5,2,8,3,10,1,6,2,12,4,9,3,11,5,2,7],
    "LoanStatus":[1,0,1,0,1,0,1,0,1,1,1,0,1,1,0,1]
}

df = pd.DataFrame(data)

X = df[["Income","CreditScore","LoanAmount","EmploymentYears"]]
y = df["LoanStatus"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦"
)

st.title("🏦 Loan Approval Prediction")

income = st.number_input("Income", min_value=0)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "Income":[income],
        "CreditScore":[credit_score],
        "LoanAmount":[loan_amount],
        "EmploymentYears":[employment_years]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")
