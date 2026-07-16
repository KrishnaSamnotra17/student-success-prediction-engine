import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("static/charts", exist_ok=True)

df = pd.read_csv("data/raw_students.csv")

plt.figure(figsize=(6, 4))
sns.countplot(x="risk_level", data=df)
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig("static/charts/class_distribution.png")
plt.close()

plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=["number"])
sns.heatmap(numeric_df.corr(), annot=True, cmap="Blues")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("static/charts/correlation_heatmap.png")
plt.close()

if "success_score" in df.columns:
    feature_cols = [col for col in numeric_df.columns if col != "success_score"]
    corr = numeric_df[feature_cols].corrwith(numeric_df["success_score"]).sort_values()
    plt.figure(figsize=(8, 5))
    corr.plot(kind="barh")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("static/charts/feature_importance.png")
    plt.close()
else:
    plt.figure(figsize=(6, 4))
    plt.text(0.5, 0.5, "No success_score column found", ha="center", va="center")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("static/charts/feature_importance.png")
    plt.close()

print("Charts generated successfully.")