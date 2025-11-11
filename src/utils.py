import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

TARGET_COL = "charges"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").copy()
    df.columns = [c.strip() for c in df.columns]

    # Basic sanity filters
    if "age" in df.columns:
        df = df[(df["age"] > 0) & (df["age"] < 100)]
    if "bmi" in df.columns:
        df = df[(df["bmi"] > 10) & (df["bmi"] < 80)]
    if TARGET_COL in df.columns:
        df = df[df[TARGET_COL] >= 0]

    return df

def split_features_target(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    num_pipe = Pipeline(
        steps=[("scaler", StandardScaler())]
    )

    cat_pipe = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ]
    )

    return preprocessor

def train_val_split(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
    )
