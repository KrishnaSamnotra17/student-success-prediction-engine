import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    LABEL_ENCODER_PATH,
    FEATURE_COLUMNS
)
from src.preprocess import preprocess_data
from src.feature_engineering import add_engineered_features

def train_model():
    df = preprocess_data()
    df = add_engineered_features(df)
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    X = df[FEATURE_COLUMNS]
    y = df["risk_level"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    print("Model, scaler, and encoder saved successfully.")

if __name__ == "__main__":
    train_model()