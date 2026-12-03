import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# Load your model or re-train if needed
@st.cache_resource
def load_model():
    data = pd.read_csv('C:/Users/Bindhu/Desktop/mlproject/prog1.csv')
    features = ['temperature', 'hour', 'weekday', 'station_load', 'energy_demand', 'traffic_level']
    X = data[features]
    y = data['optimize']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_model()

st.title("🔌 EV Charging Station Optimizer")

# User Inputs
temperature = st.slider('Temperature (°C)', 20, 40, 30)
hour = st.slider('Hour of Day (0–23)', 0, 23, 12)
weekday = st.selectbox('Day of Week', ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'])
station_load = st.slider('Station Load (%)', 0, 100, 50)
energy_demand = st.slider('Energy Demand (kWh)', 0, 100, 40)
traffic_level = st.slider('Traffic Level (0–100)', 0, 100, 50)

# Map weekday string to numeric
weekday_map = {
    'Sunday': 0, 'Monday': 1, 'Tuesday': 2, 'Wednesday': 3,
    'Thursday': 4, 'Friday': 5, 'Saturday': 6
}

# Predict button
if st.button('Check Optimization Feasibility'):
    input_data = pd.DataFrame([[
        temperature,
        hour,
        weekday_map[weekday],
        station_load,
        energy_demand,
        traffic_level
    ]], columns=['temperature', 'hour', 'weekday', 'station_load', 'energy_demand', 'traffic_level'])
    
    prediction = model.predict(input_data)[0]
    
    if prediction == 1:
        st.success("✅ This location is suitable for optimization!")
    else:
        st.error("⚠️ This location is **not** optimal for a charging station.")

