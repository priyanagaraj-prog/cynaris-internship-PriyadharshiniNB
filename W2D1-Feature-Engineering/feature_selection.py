import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import SelectKBest, f_regression

data = pd.read_csv("student_performance.csv")

features = [
    "Study_Hours",
    "Attendance",
    "Previous_Score",
    "Sleep_Hours"
]

X = data[features]
y = data["Final_Score"]

X = pd.get_dummies(
    data.drop(columns=["Final_Score"]),
    columns=["Gender", "Study_Mode", "Parental_Education"],
    dtype=int
)

selector = SelectKBest(
    score_func=f_regression,
    k=5
)

selector.fit(X, y)

feature_scores = pd.DataFrame({
    "Feature": X.columns,
    "Score": selector.scores_,
    "Selected": selector.get_support()
})

feature_scores = feature_scores.sort_values(
    by="Score",
    ascending=False
)

top_features = feature_scores.head(5)
top_features.to_csv(
    "top_5_selected_features.csv",
    index=False
)

print("Top 5 selected features:")
print(top_features.to_string(index=False))

feature_scores.to_csv(
    "feature_selection_results.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="Score",
    y="Feature"
)

plt.title("Top 5 Features for Predicting Final Score")
plt.xlabel("F-Regression Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("top_5_features.png", dpi=120)
plt.show()

print("\nFeature selection completed successfully!")
