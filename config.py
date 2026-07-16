import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(BASE_DIR, "static")
CHARTS_DIR = os.path.join(STATIC_DIR, "charts")

RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_students.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_students.csv")
PREDICTIONS_HISTORY_PATH = os.path.join(DATA_DIR, "predictions_history.csv")

MODEL_PATH = os.path.join(MODEL_DIR, "risk_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

FEATURE_COLUMNS = [
    "quiz_avg",
    "assignment_completion",
    "login_freq",
    "study_hours",
    "revision_sessions",
    "attendance",
    "previous_exam_score",
    "participation_score",
    "late_submissions",
    "engagement_score",
    "discipline_score",
    "academic_strength"
]