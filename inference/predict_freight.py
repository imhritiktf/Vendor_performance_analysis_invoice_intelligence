import joblib
import pandas as pd

MODEL_PATH = "models/predict_freight_model.pkl"
SCALER_PATH = "models/scaler.pkl"

def load_model(model_path:str = MODEL_PATH):
    model = joblib.load(model_path)
    return model

def predict_freight(input_data):
    model = load_model()
    input_df = pd.DataFrame(input_data)
    input_df['predicted_freight'] = model.predict(input_df).round()
    return input_df

if __name__ == "__main__":
    sample_input = {
        "Dollars": [18500,9000, 3000, 200]
    }
    prediction = predict_freight(sample_input)
    print(prediction)