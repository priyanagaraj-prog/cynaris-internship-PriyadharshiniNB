import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

df = pd.DataFrame({
    "student_id": range(1, 21),
    "name": [f"Student_{i}" for i in range(1, 21)],
    "age": np.random.randint(20, 26, 20),
    "math": np.random.randint(50, 100, 20),
    "python": np.random.randint(45, 100, 20),
    "ml_score": np.random.randint(40, 100, 20),
    "attended": np.random.choice([True, False], 20, p=[0.8, 0.2])
})

df.loc[[3, 7, 14], "ml_score"] = np.nan

print("=== Dataset Overview ===")
print(df.head())
print("\nShape:", df.shape)

print("\n=== Descriptive Statistics ===")
print(df.describe())

print("\n=== Dataset Information ===")
df.info()

print("\n=== Missing Values ===")
print(df.isnull().sum())

df["ml_score"] = df["ml_score"].fillna(df["ml_score"].median())

df["avg_score"] = df[["math", "python", "ml_score"]].mean(axis=1).round(1)

df["grade"] = pd.cut(
    df["avg_score"],
    bins=[0, 59, 74, 89, 100],
    labels=["F", "C", "B", "A"]
)

print("\n=== Grade Distribution ===")
print(df["grade"].value_counts().sort_index())

print("\n=== Top 5 Students ===")
print(df.nlargest(5, "avg_score")[["name", "avg_score", "grade"]])

print("\n=== Attendees vs Non-Attendees ===")
print(df.groupby("attended")["avg_score"].agg(["mean", "count"]).round(2))

numeric_columns = ["age", "math", "python", "ml_score", "avg_score"]

df[numeric_columns].hist(figsize=(12, 8), bins=10)
plt.suptitle("Distribution of Numeric Features")
plt.tight_layout()
plt.savefig("numeric_distributions.png")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df[numeric_columns].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

plt.figure(figsize=(8, 5))
df["grade"].value_counts().head(10).plot(kind="bar")
plt.title("Grade Category Counts")
plt.xlabel("Grade")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("grade_counts.png")
plt.show()
