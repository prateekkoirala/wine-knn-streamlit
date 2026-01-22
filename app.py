import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("knn_wine_model.joblib")
scaler = joblib.load("scaler.joblib")

st.title("Wine Dataset Classifier (KNN)")

st.write("Enter wine chemical properties:")

Alcohol = st.number_input("Alcohol", 0.0, 20.0, 13.0)
Malic_acid = st.number_input("Malic Acid", 0.0, 10.0, 2.0)
Ash = st.number_input("Ash", 0.0, 5.0, 2.5)
Alcalinity = st.number_input("Alcalinity of Ash", 0.0, 40.0, 15.0)
Magnesium = st.number_input("Magnesium", 0.0, 200.0, 100.0)
Total_phenols = st.number_input("Total Phenols", 0.0, 5.0, 2.0)
Flavanoids = st.number_input("Flavanoids", 0.0, 5.0, 2.0)
Nonflavanoid = st.number_input("Nonflavanoid Phenols", 0.0, 1.0, 0.3)
Proanthocyanins = st.number_input("Proanthocyanins", 0.0, 5.0, 1.5)
Color_intensity = st.number_input("Color Intensity", 0.0, 15.0, 5.0)
Hue = st.number_input("Hue", 0.0, 2.0, 1.0)
OD = st.number_input("OD280/OD315", 0.0, 5.0, 3.0)
Proline = st.number_input("Proline", 0.0, 2000.0, 500.0)

sample = np.array([[
    Alcohol, Malic_acid, Ash, Alcalinity, Magnesium,
    Total_phenols, Flavanoids, Nonflavanoid,
    Proanthocyanins, Color_intensity, Hue, OD, Proline
]])

sample_scaled = scaler.transform(sample)

if st.button("Predict"):
    prediction = model.predict(sample_scaled)[0]
    st.success(f"Predicted Wine Class: {prediction}")
