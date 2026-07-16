def generate_recommendations(features, risk_level):
    recommendations = []

    if features["quiz_avg"] < 60:
        recommendations.append("Increase quiz practice and revise weak topics every week.")
    if features["assignment_completion"] < 70:
        recommendations.append("Improve assignment completion rate and avoid missing deadlines.")
    if features["login_freq"] < 3:
        recommendations.append("Increase LMS login frequency to stay engaged with course material.")
    if features["study_hours"] < 8:
        recommendations.append("Increase weekly study time to at least 8 to 10 hours.")
    if features["revision_sessions"] < 2:
        recommendations.append("Add more revision sessions before each quiz or class test.")
    if features["attendance"] < 75:
        recommendations.append("Improve attendance because regular presence strongly affects learning continuity.")
    if features["late_submissions"] > 3:
        recommendations.append("Use a weekly planner to reduce late submissions.")

    if risk_level == "High":
        recommendations.append("Schedule mentor intervention and weekly performance review.")
    elif risk_level == "Medium":
        recommendations.append("Monitor progress for the next two weeks and follow a structured study routine.")
    else:
        recommendations.append("Maintain current performance with consistent effort and revision.")

    return recommendations