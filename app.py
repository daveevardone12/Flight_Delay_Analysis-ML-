import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Flight Delay Predictor", layout="wide")

# Title and description
st.title("✈️ Flight Delay Prediction")
st.write("Enter flight details to predict if the flight will be delayed.")

# Check if model files exist
MODEL_PATH = "flight_delay_model.pkl"
COLUMNS_PATH = "model_columns.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(COLUMNS_PATH):
    st.error("Model files not found. Please run train_model.py first to generate the model files.")
    st.stop()

# Model loading with enhanced error handling
@st.cache_resource
def load_model_and_columns():
    try:
        model = joblib.load(MODEL_PATH)
        model_columns = joblib.load(COLUMNS_PATH)
        
        # Validate loaded model
        if not hasattr(model, 'predict'):
            raise ValueError("Loaded object is not a valid scikit-learn model")
            
        if not isinstance(model_columns, list):
            raise ValueError("Model columns file is not valid")
            
        return model, model_columns
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

model, model_columns = load_model_and_columns()

# Extract options from model columns with validation
try:
    airline_options = sorted({col.split("_")[1] for col in model_columns if col.startswith("Airline_")})
    airport_from_options = sorted({col.split("_")[1] for col in model_columns if col.startswith("AirportFrom_")})
    airport_to_options = sorted({col.split("_")[1] for col in model_columns if col.startswith("AirportTo_")})
    day_options = sorted({int(col.split("_")[1]) for col in model_columns if col.startswith("DayOfWeek_")}) or list(range(1, 8))
    
    if not all([airline_options, airport_from_options, airport_to_options, day_options]):
        raise ValueError("Could not extract all required options from model columns")
        
except Exception as e:
    st.error(f"Error processing model columns: {str(e)}")
    st.stop()

# Input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        airline = st.selectbox("Airline", airline_options, key="airline")
        airport_from = st.selectbox("Departure Airport", airport_from_options, key="airport_from")
    with col2:
        airport_to = st.selectbox("Arrival Airport", airport_to_options, key="airport_to")
        day_of_week = st.selectbox("Day of Week (1=Monday)", day_options, key="day_of_week")
    
    time = st.number_input("Scheduled Time (HHMM)", min_value=0, max_value=2400, value=1200, key="time")
    length = st.number_input("Flight Length (Minutes)", min_value=30, max_value=1000, value=180, key="length")
    threshold = st.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.01, key="threshold")
    
    submitted = st.form_submit_button("Predict Delay")

def prepare_input():
    """Prepare input data matching the model's expected features"""
    input_data = {
        "Airline": airline,
        "AirportFrom": airport_from,
        "AirportTo": airport_to,
        "DayOfWeek": day_of_week,
        "Time": time,
        "Length": length
    }
    
    # Create DataFrame and ensure categorical type
    df = pd.DataFrame([input_data])
    df["DayOfWeek"] = df["DayOfWeek"].astype("category")
    
    # One-hot encode
    df_encoded = pd.get_dummies(df, columns=["Airline", "AirportFrom", "AirportTo", "DayOfWeek"])
    
    # Add missing columns with 0 values
    for col in model_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Ensure correct column order
    return df_encoded[model_columns]

if submitted:
    try:
        input_df = prepare_input()
        
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_df)[0][1]
            prediction = 1 if proba >= threshold else 0
            
            st.markdown("---")
            col1, col2 = st.columns([1, 3])
            with col1:
                if prediction == 1:
                    st.error("## DELAYED")
                else:
                    st.success("## ON TIME")
            with col2:
                st.metric("Delay Probability", f"{proba:.1%}")
                
            with st.expander("Detailed Results"):
                st.write(f"**Threshold used:** {threshold:.0%}")
                st.write(f"**Raw probabilities:**")
                st.write({
                    "On-time": f"{1-proba:.1%}",
                    "Delayed": f"{proba:.1%}"
                })
                
                # Feature importance if available
                if hasattr(model, 'feature_importances_'):
                    st.write("**Top influential features:**")
                    importance = pd.DataFrame({
                        'Feature': model_columns,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False).head(5)
                    st.dataframe(importance)
                    
        else:
            prediction = model.predict(input_df)[0]
            if prediction == 1:
                st.error("## DELAYED")
            else:
                st.success("## ON TIME")
                
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        st.error("Please check your input values and try again")