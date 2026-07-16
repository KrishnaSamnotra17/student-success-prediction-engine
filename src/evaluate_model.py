import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from config import PROCESSED_DATA_PATH, MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS
from src.preprocess import preprocess_data
from src.feature_engineering import add_engineered_features

def evaluate_model():
    df = preprocess_data()
    df = add_engineered_features(df)

    X = df[FEATURE_COLUMNS]
    y = df["risk_level"]

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    y_encoded = label_encoder.transform(y)
    X_scaled = scaler.transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    
if __name__ == "__main__":
    evaluate_model()