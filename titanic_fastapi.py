"""
FastAPI – Spaceship Titanic Prediction API
Run with:
uvicorn titanic_fastapi:app --reload

Docs:
http://127.0.0.1:8000/docs
"""

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Path model
PKL_PATH = Path("models/pipeline.pkl")

# Auto train
if not PKL_PATH.exists():
    from main_pipeline import run
    print("[FastAPI] Model not found → training pipeline...")
    run()

# Load model
pipeline = pickle.load(open(PKL_PATH, "rb"))

app = FastAPI(title="Spaceship Titanic Prediction API")

# Schema input
class TitanicFeatures(BaseModel):
    HomePlanet: str
    CryoSleep: bool
    Destination: str
    VIP: bool
    Deck: str
    Side: str
    Age: float
    RoomService: float
    FoodCourt: float
    ShoppingMall: float
    Spa: float
    VRDeck: float
    Cabin_num: float
    Group_size: float
    TotalSpending: float


@app.get("/")
def root():
    return {"message": "Titanic ML API is running"}


@app.post("/predict")
def predict(data: TitanicFeatures):
    df = pd.DataFrame([data.model_dump()])

    pred = pipeline.predict(df)

    result = "Transported" if pred[0] == 1 else "Not Transported"

    return {"prediction": result}