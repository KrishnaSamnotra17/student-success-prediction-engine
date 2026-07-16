from flask import Flask, render_template, request
import pandas as pd
import os

from config import PREDICTIONS_HISTORY_PATH
from src.predict import predict_student, predict_batch
from src.recommend import generate_recommendations

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    input_data = {
        "quiz_avg": float(request.form["quiz_avg"]),
        "assignment_completion": float(request.form["assignment_completion"]),
        "login_freq": int(request.form["login_freq"]),
        "study_hours": float(request.form["study_hours"]),
        "revision_sessions": int(request.form["revision_sessions"]),
        "attendance": float(request.form["attendance"]),
        "previous_exam_score": float(request.form["previous_exam_score"]),
        "participation_score": int(request.form["participation_score"]),
        "late_submissions": int(request.form["late_submissions"])
    }

    prediction_result = predict_student(input_data)
    recommendations = generate_recommendations(input_data, prediction_result["prediction"])

    row = input_data.copy()
    row["predicted_risk"] = prediction_result["prediction"]
    row["high_prob"] = prediction_result["probabilities"].get("High", 0)
    row["medium_prob"] = prediction_result["probabilities"].get("Medium", 0)
    row["low_prob"] = prediction_result["probabilities"].get("Low", 0)

    history_df = pd.DataFrame([row])

    if os.path.exists(PREDICTIONS_HISTORY_PATH):
        old_df = pd.read_csv(PREDICTIONS_HISTORY_PATH)
        history_df = pd.concat([old_df, history_df], ignore_index=True)

    history_df.to_csv(PREDICTIONS_HISTORY_PATH, index=False)

    return render_template(
        "result.html",
        input_data=input_data,
        result=prediction_result,
        recommendations=recommendations
    )

@app.route("/dashboard")
def dashboard():
    metrics = {}
    if os.path.exists(PREDICTIONS_HISTORY_PATH):
        df = pd.read_csv(PREDICTIONS_HISTORY_PATH)
        metrics["total_predictions"] = len(df)
        metrics["high_risk_count"] = int((df["predicted_risk"] == "High").sum())
        metrics["medium_risk_count"] = int((df["predicted_risk"] == "Medium").sum())
        metrics["low_risk_count"] = int((df["predicted_risk"] == "Low").sum())
    else:
        metrics["total_predictions"] = 0
        metrics["high_risk_count"] = 0
        metrics["medium_risk_count"] = 0
        metrics["low_risk_count"] = 0

    return render_template("dashboard.html", metrics=metrics)

@app.route("/batch-upload", methods=["GET", "POST"])
def batch_upload():
    results = None
    if request.method == "POST":
        file = request.files["file"]
        df = pd.read_csv(file)
        results = predict_batch(df)
        results = results.to_dict(orient="records")
    return render_template("batch_upload.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)