import json
import os
import pickle
import pandas as pd
import sys

sys.path.append("/opt/ml/model")
sys.path.append("/opt/ml/code")

JSON_CONTENT_TYPE="application/json"

def model_fn(model_dir):

    with open(
        os.path.join(model_dir,"pipeline.pkl"),
        "rb"
    ) as f:

        model=pickle.load(f)

    return model


def input_fn(request_body,request_content_type):

    payload=json.loads(request_body)

    return pd.DataFrame([payload])


def predict_fn(input_data,model):

    pred=model.predict(input_data)

    result="Transported" if pred[0]==1 else "Not Transported"

    return {"prediction":result}


def output_fn(prediction,accept):

    return json.dumps(prediction),JSON_CONTENT_TYPE