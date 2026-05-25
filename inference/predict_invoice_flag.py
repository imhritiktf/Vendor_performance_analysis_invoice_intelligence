import joblib
import pandas as pd
import numpy as np

MODEL_PATH = "models/predict_flag_invoice.pkl"
SCALER_PATH = "models/scaler.pkl"

def load_model(model_path:str = MODEL_PATH):
    model = joblib.load(model_path)
    return model

def load_scaler(scaler_path:str = SCALER_PATH):
    scaler = joblib.load(scaler_path)
    return scaler

def predict_invoice_flag(input_data):
    model = load_model()
    scaler = load_scaler()

    input_df = pd.DataFrame(input_data)
    input_df_scaled = scaler.transform(input_df)

    input_df['predicted_flag'] = model.predict(input_df_scaled)
    return input_df

if __name__ == "__main__":
    sample_input = [{
    "invoice_quantity": 10000,
    "invoice_dollars": 120000,
    "Freight": 800,
    "total_item_quantity": 9500,
    "total_item_dollars": 110000,
    "avg_receiving_delay": 15
}]
    
    prediction = predict_invoice_flag(sample_input)
    print(prediction)
