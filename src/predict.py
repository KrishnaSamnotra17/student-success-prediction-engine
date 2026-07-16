import joblib
import pandas as pd

from config import MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS
from src.feature_engineering import add_engineered_features

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

def prepare_input(input_data):
    df = pd.DataFrame([input_data])
    df = add_engineered_features(df)
    return df[FEATURE_COLUMNS]

def predict_student(input_data):
    df = prepare_input(input_data)
    X_scaled = scaler.transform(df)

    pred_encoded = model.predict(X_scaled)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    probas = model.predict_proba(X_scaled)[0]
    class_labels = label_encoder.inverse_transform(range(len(probas)))

    top_features = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    return {
        "prediction": pred_label,
        "probabilities": {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(class_labels, probas)
        },
        "top_features": top_features
    }

def predict_batch(df):
    df = add_engineered_features(df)
    X = df[FEATURE_COLUMNS]
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    pred_labels = label_encoder.inverse_transform(preds)
    probas = model.predict_proba(X_scaled)

    df["predicted_risk"] = pred_labels
    df["prob_high"] = probas[:, list(label_encoder.classes_).index("High")]
    df["prob_low"] = probas[:, list(label_encoder.classes_).index("Low")]
    df["prob_medium"] = probas[:, list(label_encoder.classes_).index("Medium")]

    return df