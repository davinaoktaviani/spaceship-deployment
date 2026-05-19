import sys
import os
import json
import boto3
import streamlit as st
import pandas as pd

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

# SageMaker endpoint
ENDPOINT_NAME = "spaceship-endpoint"
REGION = "us-east-1"

runtime = boto3.client(
    "sagemaker-runtime",
    region_name=REGION
)

st.title("ASG 04 MD - Davina - Spaceship Titanic Model Deployment")

# Input user
Age = st.number_input("Age", 0, 100, 30)
RoomService = st.number_input("RoomService", 0, 5000, 0)
FoodCourt = st.number_input("FoodCourt", 0, 5000, 0)
ShoppingMall = st.number_input("ShoppingMall", 0, 5000, 0)
Spa = st.number_input("Spa", 0, 5000, 0)
VRDeck = st.number_input("VRDeck", 0, 5000, 0)

HomePlanet = st.selectbox(
    "HomePlanet",
    ["Europa", "Earth", "Mars"]
)

CryoSleep = st.selectbox(
    "CryoSleep",
    [True, False]
)

Destination = st.selectbox(
    "Destination",
    ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"]
)

VIP = st.selectbox(
    "VIP",
    [True, False]
)

Deck = st.selectbox(
    "Deck",
    ["A", "B", "C", "D", "E", "F", "G", "T"]
)

Side = st.selectbox(
    "Side",
    ["P", "S"]
)

Cabin_num = st.number_input(
    "Cabin Number",
    0,
    2000,
    120
)

# Feature engineering
TotalSpending = (
    RoomService
    + FoodCourt
    + ShoppingMall
    + Spa
    + VRDeck
)

Group_size = 1

input_data = pd.DataFrame({
    "HomePlanet":[HomePlanet],
    "CryoSleep":[CryoSleep],
    "Destination":[Destination],
    "VIP":[VIP],
    "Deck":[Deck],
    "Side":[Side],
    "Age":[Age],
    "RoomService":[RoomService],
    "FoodCourt":[FoodCourt],
    "ShoppingMall":[ShoppingMall],
    "Spa":[Spa],
    "VRDeck":[VRDeck],
    "Cabin_num":[Cabin_num],
    "Group_size":[Group_size],
    "TotalSpending":[TotalSpending]
})

# Prediction
if st.button("Predict"):

    features = input_data.to_dict(
        orient="records"
    )[0]

    try:

        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps(features)
        )

        result = json.loads(
            response["Body"]
            .read()
            .decode()
        )["prediction"]

        if result == "Transported":
            st.success("Passenger Transported")
        else:
            st.error("Passenger Not Transported")

    except Exception as e:
        st.error(
            f"Prediction Error: {e}"
        )