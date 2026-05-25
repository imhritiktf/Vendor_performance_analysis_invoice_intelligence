import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sqlalchemy import text
username = "root"
password = "h9920789401"
host = "localhost"
port = 3306
database = "customer_behavior"
    
engine = create_engine(f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}")

def load_vendor_invoice_data():
    with engine.connect() as conn:
        df = pd.read_sql_query("SELECT * FROM vendor_invoice", conn)
    return df

def prepare_features(df: pd.DataFrame):
    X = vendor_df[['Dollars']]
    y=vendor_df['Freight']
    return X,y

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)