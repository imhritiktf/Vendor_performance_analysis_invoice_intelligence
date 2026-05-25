from data_preprocessing import load_invoice_data, create_invoice_risk_label ,apply_label,split_data,scale_features
from model_evaluation import train_random_forest_classifier, evaluate_model
from sqlalchemy import create_engine;
import joblib

FEATURES =['invoice_quantity',
 'invoice_dollars',
 'Freight',
 'total_item_quantity',
 'total_item_dollars',
 'avg_receiving_delay']

TARGET ='flag_invoice'

def main():
    username = "root"
    password = "h9920789401"
    host = "localhost"
    port = 3306
    database = "customer_behavior"

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    
        
    engine = create_engine(f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}")
    
    # Load Data
    df = load_invoice_data(engine)
    df = apply_label(df)

    # Preopare data
    X_train, X_test, y_train, y_test = split_data(df, FEATURES,TARGET)
    X_train_scaled, X_test_scaled = scale_features(X_train,X_test,"models/scaler.pkl")

    # Train and evaluate models
    random_search = random_search(X_train_scaled,y_train)

    evaluate_model(random_search, X_test_scaled, y_test, "Random Forest Classifier")

    # Save best model
    joblib.dump(random_search.best_estimator_, "models/predict_flag_invoice.pkl")

if __name__ == "__main__":
    main()
    