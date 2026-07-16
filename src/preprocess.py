import pandas as pd
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH

def preprocess_data():
    df = pd.read_csv(RAW_DATA_PATH)

    numeric_cols = [
        "quiz_avg",
        "assignment_completion",
        "login_freq",
        "study_hours",
        "revision_sessions",
        "attendance",
        "previous_exam_score",
        "participation_score",
        "late_submissions"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    df = df.drop_duplicates()

    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df

if __name__ == "__main__":
    preprocess_data()
    print("Data preprocessing complete.")