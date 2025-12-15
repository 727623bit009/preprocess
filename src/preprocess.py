import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import KNNImputer

def preprocess_data(df, sample_size=10000):
    """
    Preprocess dataset for anomaly detection:
    - Sampling
    - Handle missing values using KNN Imputer
    - Encode categorical columns
    - Process InvoiceDate
    - Remove impossible values
    """

    # 1️⃣ Sample for speed
    df = df.sample(n=min(sample_size, len(df)), random_state=42)

    # 2️⃣ Identify categorical and numeric columns
    cat_cols = ["Invoice", "StockCode", "Description", "Customer ID", "Country"]
    num_cols = ["Quantity", "Price"]

    # 3️⃣ Process InvoiceDate
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["InvoiceTimestamp"] = df["InvoiceDate"].astype("int64") // 10**9
    num_cols.append("InvoiceTimestamp")
    df.drop(columns=["InvoiceDate"], inplace=True)

    # 4️⃣ Encode categorical columns
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le

    # 5️⃣ KNN Imputer for numeric + encoded categorical columns
    df_imputed = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(df), columns=df.columns)

    # 6️⃣ Convert categorical columns back to original labels
    for col in cat_cols:
        df_imputed[col] = df_imputed[col].round().astype(int)
        df_imputed[col] = le_dict[col].inverse_transform(df_imputed[col])

    # 7️⃣ Remove impossible numeric values
    df_imputed = df_imputed[df_imputed["Quantity"] > 0]
    df_imputed = df_imputed[df_imputed["Price"] >= 0]

    return df_imputed
