import numpy as np
import streamlit as st
import joblib
model = joblib.load("loan_model.pkl")       
scaler = joblib.load("loan_scaler.pkl")    
st.title("Loan approval prediction app")
cs = st.number_input("Enter the  cibil score", min_value=0)
cv = st.number_input("Enter the Commercial assets value", min_value=0)
la = st.number_input("Enter the Loan amount", min_value=0)
if st.button("Predict"):
    inp = np.array([[cs, cv, la]])
    pre = scaler.transform(inp)
    pred = model.predict(pre)[0]
    if pred == 0:
        st.success("Loan is approved")
    else:
        st.error("Loan is rejected")
