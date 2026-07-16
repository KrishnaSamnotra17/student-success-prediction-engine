import pandas as pd
from config import PROCESSED_DATA_PATH

def add_engineered_features(df):
    df = df.copy()

    df["engagement_score"] = (
        0.4 * (df["login_freq"] / 7 * 100) +
        0.3 * df["attendance"] +
        0.3 * (df["participation_score"] / 10 * 100)
    )

    df["discipline_score"] = (
        df["assignment_completion"] - (df["late_submissions"] * 4)
    )

    df["academic_strength"] = (
        0.6 * df["quiz_avg"] + 0.4 * df["previous_exam_score"]
    )

    return df

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df = add_engineered_features(df)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print("Feature engineering complete.")