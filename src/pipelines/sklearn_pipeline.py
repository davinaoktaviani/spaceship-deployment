from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from src.features.preprocessor import build_preprocessor

def build_pipeline():

    preprocessor = build_preprocessor()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ])

    return pipeline