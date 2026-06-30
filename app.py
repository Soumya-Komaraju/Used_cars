import streamlit as st
import pandas as pd
import pickle
from train_model import train

st.title("Car Price Prediction App")

uploaded_file = st.file_uploader(
    "Upload your dataset (CSV format)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Dataset Preview:")
    st.dataframe(df.head())

    st.success("Dataset uploaded successfully!")

    scores, best_model_name = train(df)

    st.markdown("### Model Performance:")
    for model_name, score in scores.items():
        st.write(f"- {model_name}: {score:.2f}")

    st.success(f"Best Model: {best_model_name}")

    brand = st.selectbox("Select Car Brand", df["brand"].unique())

    year = st.number_input(
        "Enter Year of Manufacture",
        min_value=1900,
        max_value=2024,
        value=2020
    )

    km_driven = st.number_input(
        "Enter Kilometers Driven",
        min_value=0,
        value=10000
    )

    fuel_type = st.selectbox(
        "Select Fuel Type",
        df["fuel_type"].unique()
    )

    if st.button("Predict Price"):

        with open("model.pkl", "rb") as f:
            model = pickle.load(f)

        input_data = pd.DataFrame({
            "brand": [brand],
            "year": [year],
            "km_driven": [km_driven],
            "fuel_type": [fuel_type]
        })

        input_data["brand"] = input_data["brand"].astype("category").cat.codes
        input_data["fuel_type"] = input_data["fuel_type"].astype("category").cat.codes

        predicted_price = model.predict(input_data)[0]

        st.success(f"Predicted Car Price: ₹{predicted_price:,.2f}")