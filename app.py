import streamlit as st
import pandas as pd
import pickle

# Set up the web page
st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title("🔮 Telco Customer Churn Predictor")
st.write("Input customer account data below to check their churn probability status.")

# 1. Load the preprocessor and model built in train.py
@st.cache_resource
def load_saved_artifacts():
    with open('preprocessor.pkl', 'rb') as f:
        prep = pickle.load(f)
    with open('model.pkl', 'rb') as f:
        mdl = pickle.load(f)
    return prep, mdl

try:
    preprocessor, model = load_saved_artifacts()
except FileNotFoundError:
    st.error("Missing saved files! Please execute 'python train.py' inside your environment before running this app.")
    st.stop()

# 2. Setup user input fields matching our trained columns
st.subheader("Customer Details Form")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months active with company)", min_value=1, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=65.0)
    total_charges = st.number_input("Total Charges accumulated ($)", min_value=10.0, max_value=9000.0, value=780.0)

with col2:
    contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
    tech_support = st.selectbox("Tech Support Active", ['No', 'Yes', 'No internet service'])
    payment_method = st.selectbox("Payment Method Type", [
        'Electronic check', 
        'Mailed check', 
        'Bank transfer (automatic)', 
        'Credit card (automatic)'
    ])

# 3. Predict button logic
if st.button("Calculate Churn Risk Level"):
    # Convert input fields directly back into a structured pandas DataFrame
    input_data = pd.DataFrame([{
        'tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Contract': contract,
        'PaymentMethod': payment_method,
        'TechSupport': tech_support
    }])
    
    # Run the raw input variables through our saved preprocessor transformations
    processed_input = preprocessor.transform(input_data)
    
    # Calculate inference values
    prob = model.predict_proba(processed_input)[0][1]
    prediction = model.predict(processed_input)[0]
    
    st.markdown("---")
    st.subheader("Risk Evaluation Matrix Results")
    
    # Display distinct outputs based on probability scores
    if prob >= 0.50:
        st.error(f"⚠️ **High Churn Risk Potential:** {prob * 100:.1f}% Churn Probability")
        st.warning("Action: Flag profile for urgent proactive retention outreach operations.")
    else:
        st.success(f"✅ **Low Churn Risk Profile:** {(1 - prob) * 100:.1f}% Customer Stability Probability")