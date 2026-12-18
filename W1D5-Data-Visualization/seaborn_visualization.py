import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(42)

data = pd.DataFrame({
    "Hours_Studied": np.random.randint(1, 10, 50),
    "Attendance": np.random.randint(60, 100, 50),
    "Previous_Score": np.random.randint(40, 100, 50),
    "Final_Score": np.random.randint(35, 100, 50)
})

plt.figure(figsize=(8, 5))
sns.histplot(data=data, x="Final_Score", kde=True)
plt.title("Distribution of Final Scores")
plt.savefig("score_distribution.png", dpi=100)
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=data,
    x="Hours_Studied",
    y="Final_Score"
)
plt.title("Study Hours vs Final Score")
plt.savefig("study_vs_score.png", dpi=100)
plt.show()

plt.figure(figsize=(8, 5))
sns.heatmap(
    data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Student Performance Correlation")
plt.savefig("correlation_heatmap.png", dpi=100)
plt.show()

print("All Seaborn visualizations generated successfully!")
