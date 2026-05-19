import json
import os
import boto3
import streamlit as st
import pandas as pd
from botocore.exceptions import ClientError, NoCredentialsError


ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "spaceship-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")


@st.cache_resource
def get_runtime():
    return boto3.client(
        "sagemaker-runtime",
        region_name=REGION
    )

def invoke_endpoint(features):
    runtime = get_runtime()

    payload = {
        "instances": [features]
    }

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload)
    )

    result = json.loads(response["Body"].read().decode("utf-8"))
    return result


st.set_page_config(page_title="Spaceship Titanic Prediction")
st.title("Spaceship Titanic Model Deployment")

st.markdown("Predict whether a passenger will be **Transported or Not**")

# INPUT USER
Age = st.number_input("Age", 0, 100, 30)
RoomService = st.number_input("RoomService", 0, 5000, 0)
FoodCourt = st.number_input("FoodCourt", 0, 5000, 0)
ShoppingMall = st.number_input("ShoppingMall", 0, 5000, 0)
Spa = st.number_input("Spa", 0, 5000, 0)
VRDeck = st.number_input("VRDeck", 0, 5000, 0)

HomePlanet = st.selectbox("HomePlanet", ["Europa", "Earth", "Mars"])
CryoSleep = st.selectbox("CryoSleep", [True, False])
Destination = st.selectbox("Destination", ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"])
VIP = st.selectbox("VIP", [True, False])
Deck = st.selectbox("Deck", ["A", "B", "C", "D", "E", "F", "G", "T"])
Side = st.selectbox("Side", ["P", "S"])
Cabin_num = st.number_input("Cabin Number", 0, 2000, 120)

# FEATURE ENGINEERING
TotalSpending = RoomService + FoodCourt + ShoppingMall + Spa + VRDeck
Group_size = 1

input_data = {
    "HomePlanet": HomePlanet,
    "CryoSleep": CryoSleep,
    "Destination": Destination,
    "VIP": VIP,
    "Deck": Deck,
    "Side": Side,
    "Age": Age,
    "RoomService": RoomService,
    "FoodCourt": FoodCourt,
    "ShoppingMall": ShoppingMall,
    "Spa": Spa,
    "VRDeck": VRDeck,
    "Cabin_num": Cabin_num,
    "Group_size": Group_size,
    "TotalSpending": TotalSpending
}


if st.button("Predict"):

    try:
        result = invoke_endpoint(input_data)

        label = result["labels"][0]
        probs = result["probabilities"][0]

        if label == "Transported":
            st.success("Passenger Transported")
        else:
            st.error("Passenger Not Transported")

        st.write("Probabilities:")
        st.bar_chart({"probability": probs})

    except NoCredentialsError:
        st.error("AWS credentials not found (check IAM Role EC2)")
    except ClientError as e:
        st.error(f"AWS Error: {e.response['Error'].get('Message', str(e))}")