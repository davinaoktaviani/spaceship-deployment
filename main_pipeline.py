import pickle
from src.data.loader import load_data
from src.features.preprocessor import feature_engineering
from src.pipelines.sklearn_pipeline import build_pipeline

def run():

    df = load_data("data/raw/train.csv")

    df = feature_engineering(df)

    X = df.drop(columns=["Transported"])
    y = df["Transported"].astype(int)

    pipeline = build_pipeline()

    pipeline.fit(X, y)

    with open("models/pipeline.pkl", "wb") as f:
        pickle.dump(pipeline, f)

    print("Training selesai, pipeline disimpan!")

if __name__ == "__main__":
    run()