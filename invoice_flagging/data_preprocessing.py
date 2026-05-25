from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

def load_invoice_data(engine):
    query = """
    with purchase_agg as (SELECT 
        p.PONumber,
        COUNT(DISTINCT p.Brand) AS total_brands,
        SUM(p.Quantity) AS total_item_quantity,
        SUM(p.Dollars) AS total_item_dollars,
        AVG(DATEDIFF(p.ReceivingDate, p.PODate)) AS avg_receiving_delay
    FROM purchases p
    GROUP BY p.PONumber)
    
    select 
        vi.PONumber,
        vi.Quantity as invoice_quantity,
        vi.Dollars as invoice_dollars,
        vi.Freight,
        DATEDIFF(vi.InvoiceDate,vi.PODate) as days_po_to_invoice,
        DATEDIFF(vi.PayDate, vi.InvoiceDate) as days_to_pay,
        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay
    
    from vendor_invoice vi
    left join purchase_agg pa
        on vi.PONumber = pa.PONumber
        
    """

    df = pd.read_sql_query(query,engine)
    return df

def create_invoice_risk_label(row):
    # Invoice total mismatch with item-levl total
    if(abs(row['invoice_dollars'] - row['total_item_dollars'])> 5):
        return 1
    if(row['avg_receiving_delay']>10):
        return 1
    return 0

def apply_label(df):
    df['flag_invoice'] = df.apply(create_invoice_risk_label, axis=1)
    return df

def split_data(df, features, target):
    X = df[features]
    y = df[target]

    return train_test_split(X, y, test_size=0.2, random_state=42)

def scale_features(X_train, X_test, scaler_path):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test) 

    joblib.dump(scaler, "../models/scaler.pkl")
    return X_train_scaled, X_test_scaled

