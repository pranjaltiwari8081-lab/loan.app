import numpy as np
import streamlit as st
import joblib
model = joblib.load("loan_model.pkl")       
scaler = joblib.load("loan_scaler.pkl")    
st.title("Loan approval prediction app")
st.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcT11wg1mDJf1_5nHAryz_z3NPyo_1dNO94-mA&s",width=800)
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
st.write("❤❤❤Made by Pranjal Tiwari❤❤❤")