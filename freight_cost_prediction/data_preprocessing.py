import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import text


def load_vendor_invoice_data(engine):
    return pd.read_sql_query(text("SELECT * FROM vendor_invoice"), engine)

def prepare_features(df: pd.DataFrame):
    X = df[['Dollars']]
    y = df['Freight']
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)