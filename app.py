import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide"
)



model = joblib.load("credit_risk.pkl")
feature_columns = joblib.load("feature_columns.pkl")


st.title("Credit Risk Prediction App")
st.write("Predict whether a loan applicant is risky or safe.")


def prepare_input():
    input_data = {col: 0 for col in feature_columns}

    
    if "age" in input_data:
        input_data["age"] = age
    if "amount" in input_data:
        input_data["amount"] = amount
    if "duration" in input_data:
        input_data["duration"] = duration
    if "installment_rate" in input_data:
        input_data["installment_rate"] = installment_rate
    if "present_residence" in input_data:
        input_data["present_residence"] = present_residence
    if "number_credits" in input_data:
        input_data["number_credits"] = number_credits


    status_col = f"status_{checking_status}"
    if status_col in input_data:
        input_data[status_col] = 1

    credit_col = f"credit_history_{credit_history}"
    if credit_col in input_data:
        input_data[credit_col] = 1

    purpose_col = f"purpose_{purpose}"
    if purpose_col in input_data:
        input_data[purpose_col] = 1

    installment_col = f"other_installment_plans_{other_installment}"
    if installment_col in input_data:
        input_data[installment_col] = 1

    return pd.DataFrame([input_data])


left_col, right_col = st.columns([1.2, 0.8], gap="large")

with left_col:
    st.subheader("Applicant Information")

    age = st.slider("Age", 18, 75, 30)
    amount = st.slider("Loan Amount", 100, 20000, 5000)
    duration = st.slider("Loan Duration (Months)", 6, 72, 24)
    installment_rate = st.slider("Installment Rate", 1, 4, 2)
    present_residence = st.slider("Years at Current Residence", 1, 4, 2)
    number_credits = st.slider("Number of Existing Credits", 1, 4, 1)

    checking_status = st.selectbox(
        "Checking Account Status",
        [
            "no checking account",
            "<0",
            "0<=X<200",
            ">=200"
        ]
    )

    credit_history = st.selectbox(
        "Credit History",
        [
            "critical account/other credits existing",
            "existing credits paid back duly till now",
            "delay in paying off in the past",
            "all credits at this bank paid back duly",
            "no credits taken/all credits paid back duly"
        ]
    )

    purpose = st.selectbox(
        "Loan Purpose",
        [
            "car (new)",
            "car (used)",
            "furniture/equipment",
            "radio/television",
            "domestic appliances",
            "repairs",
            "education",
            "vacation",
            "retraining",
            "business",
            "others"
        ]
    )

    other_installment = st.selectbox(
        "Other Installment Plans",
        ["bank", "stores", "none"]
    )

    predict_btn = st.button("Predict Credit Risk", use_container_width=True)

with right_col:
    st.subheader("Prediction Result")

    if predict_btn:
        input_df = prepare_input()

        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0][1]
        else:
            probability = None

        if prediction == 1:
            st.error("⚠️ Risky Customer")
        else:
            st.success("✅ Safe Customer")

        if probability is not None:
            st.metric("Risk Probability", f"{probability * 100:.2f}%")
            st.progress(float(probability))

        with st.expander("Input Data Used for Prediction"):
            st.dataframe(input_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Applicant Summary")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Age:** {age}")
            st.write(f"**Loan Amount:** ${amount}")
            st.write(f"**Duration:** {duration} months")
            st.write(f"**Checking Status:** {checking_status}")

        with col2:
            st.write(f"**Credit History:** {credit_history}")
            st.write(f"**Purpose:** {purpose}")
            st.write(f"**Installment Plan:** {other_installment}")
            st.write(f"**Existing Credits:** {number_credits}")