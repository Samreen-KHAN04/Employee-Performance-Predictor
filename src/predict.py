import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

def predict_employee(data_dict):
    df = pd.DataFrame([data_dict])
    prediction = model.predict(df)[0]
    return prediction