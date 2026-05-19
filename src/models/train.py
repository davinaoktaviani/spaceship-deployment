from sklearn.linear_model import LogisticRegression

def train_model(pipeline, X, y):
    pipeline.fit(X, y)
    return pipeline