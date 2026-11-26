import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Airline Passenger Satisfaction Predictor", page_icon="✈️", layout="wide")

@st.cache_resource
def load_artifacts():
    return joblib.load("airline_model.pkl")

artifacts = load_artifacts()
model = artifacts["model"]
encoders = artifacts["encoders"]
target_encoder = artifacts["target_encoder"]
feature_names = artifacts["feature_names"]

st.title("✈️ Airline Passenger Satisfaction Predictor")
st.write("Adjust the passenger details and flight service ratings below to predict satisfaction.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Passenger Profile")
    gender = st.selectbox("Gender", encoders["Gender"].classes_)
    customer_type = st.selectbox("Customer Type", encoders["Customer Type"].classes_)
    age = st.slider("Age", 7, 85, 35)
    travel_type = st.selectbox("Type of Travel", encoders["Type of Travel"].classes_)
    flight_class = st.selectbox("Class", encoders["Class"].classes_)
    flight_distance = st.number_input("Flight Distance (miles)", min_value=50, max_value=5000, value=1200)

with col2:
    st.subheader("Digital & Boarding (0-5)")
    wifi = st.slider("Inflight Wifi Service", 0, 5, 4)
    time_conv = st.slider("Departure/Arrival Time Convenient", 0, 5, 3)
    online_booking = st.slider("Ease of Online Booking", 0, 5, 4)
    gate_loc = st.slider("Gate Location", 1, 5, 3)
    online_boarding = st.slider("Online Boarding", 0, 5, 4)
    checkin = st.slider("Check-in Service", 0, 5, 4)

with col3:
    st.subheader("Inflight & Delays")
    seat_comfort = st.slider("Seat Comfort", 0, 5, 4)
    entertainment = st.slider("Inflight Entertainment", 0, 5, 4)
    onboard_service = st.slider("On-board Service", 0, 5, 4)
    leg_room = st.slider("Leg Room Service", 0, 5, 4)
    baggage = st.slider("Baggage Handling", 1, 5, 4)
    inflight_service = st.slider("Inflight Service", 0, 5, 4)
    cleanliness = st.slider("Cleanliness", 0, 5, 4)
    food_drink = st.slider("Food and Drink", 0, 5, 3)
    dep_delay = st.number_input("Departure Delay (minutes)", min_value=0, max_value=1500, value=0)
    arr_delay = st.number_input("Arrival Delay (minutes)", min_value=0, max_value=1500, value=0)

if st.button("Predict Satisfaction", type="primary"):
    input_data = {
        "Gender": encoders["Gender"].transform([gender])[0],
        "Customer Type": encoders["Customer Type"].transform([customer_type])[0],
        "Age": age,
        "Type of Travel": encoders["Type of Travel"].transform([travel_type])[0],
        "Class": encoders["Class"].transform([flight_class])[0],
        "Flight Distance": flight_distance,
        "Inflight wifi service": wifi,
        "Departure/Arrival time convenient": time_conv,
        "Ease of Online booking": online_booking,
        "Gate location": gate_loc,
        "Food and drink": food_drink,
        "Online boarding": online_boarding,
        "Seat comfort": seat_comfort,
        "Inflight entertainment": entertainment,
        "On-board service": onboard_service,
        "Leg room service": leg_room,
        "Baggage handling": baggage,
        "Checkin service": checkin,
        "Inflight service": inflight_service,
        "Cleanliness": cleanliness,
        "Departure Delay in Minutes": dep_delay,
        "Arrival Delay in Minutes": float(arr_delay)
    }
    input_df = pd.DataFrame([input_data])[feature_names]
    pred_idx = model.predict(input_df)[0]
    pred_prob = model.predict_proba(input_df)[0][pred_idx]
    label = target_encoder.inverse_transform([pred_idx])[0]

    if label == "satisfied":
        st.success(f"Prediction: **{label.upper()}** (Confidence: {pred_prob*100:.1f}%)")
    else:
        st.warning(f"Prediction: **{label.upper()}** (Confidence: {pred_prob*100:.1f}%)")
