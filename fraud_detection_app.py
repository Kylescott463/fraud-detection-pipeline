import streamlit as st
import pandas as pd
import joblib

# Load the trained model and optimized threshold
artifact = joblib.load('fraud_detection_pipeline.pkl')
model = artifact['model']
threshold = artifact['threshold']

st.title("Fraud Detection Prediction App")
st.markdown("Enter transaction details to check for potential fraud.")

# User Inputs 
transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])
amount = st.number_input("Amount", min_value=0.0, value=1000.0)
old_balance_org = st.number_input("Sender Old Balance", min_value=0.0, value=10000.0)
new_balance_org = st.number_input("Sender New Balance", min_value=0.0, value=9000.0)
old_balance_dest = st.number_input("Receiver Old Balance", min_value=0.0, value=0.0)
new_balance_dest = st.number_input("Receiver New Balance", min_value=0.0, value=0.0)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": old_balance_org,
        "newbalanceOrig": new_balance_org,
        "oldbalanceDest": old_balance_dest,
        "newbalanceDest": new_balance_dest
    }])

    # Sanity check warning
    if new_balance_org > old_balance_org:
        st.warning(
            "⚠️ Sender new balance is higher than old balance — please double-check the input."
        )

    # Prediction using tuned threshold (not default 50%)
    probability = model.predict_proba(input_data)[0][1]
    prediction = int(probability >= threshold)

    # Output
    st.write(f"Fraud probability: **{probability:.2%}**")
    st.caption(f"Decision threshold: {threshold:.2%}")

    if prediction == 1:
        st.error("🚨 This transaction is flagged as POTENTIAL FRAUD.")
    else:
        st.success("✅ This transaction looks legitimate.")