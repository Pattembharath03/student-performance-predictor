import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("student.csv")

# Prepare data
X = df.drop("final_score", axis=1)
y = df["final_score"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# UI
st.title("🎓 Student Performance Predictor")

hours = st.slider("Study Hours", 0, 10)
attendance = st.slider("Attendance %", 0, 100)
previous = st.slider("Previous Marks", 0, 100)
sleep = st.slider("Sleep Hours", 0, 10)

if st.button("Predict"):
    input_data = pd.DataFrame([[hours, attendance, previous, sleep]],
        columns=["hours_studied", "attendance", "previous_marks", "sleep_hours"])
    
    result = model.predict(input_data)

    st.success(f"Predicted Marks: {result[0]:.2f}")