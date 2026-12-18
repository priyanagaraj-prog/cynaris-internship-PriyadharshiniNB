import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

data = pd.read_csv("student_performance.csv")

features = [
    "Study_Hours",
    "Attendance",
    "Previous_Score",
    "Sleep_Hours"
]

X = data[features]

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler()
}

scaled_results = {}

for name, scaler in scalers.items():
    scaled_values = scaler.fit_transform(X)

    scaled_results[name] = pd.DataFrame(
        scaled_values,
        columns=features
    )

    print(f"\n{name}")
    print(scaled_results[name].describe().loc[
        ["mean", "std", "min", "50%", "max"]
    ].round(3))

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for i, feature in enumerate(features):
    sns.histplot(
        data=data,
        x=feature,
        kde=True,
        ax=axes[i]
    )
    axes[i].set_title(f"Original: {feature}")

plt.tight_layout()
plt.savefig("original_distributions.png", dpi=120)
plt.show()

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for row, (name, scaled_data) in enumerate(scaled_results.items()):
    for col, feature in enumerate(features):
        sns.histplot(
            data=scaled_data,
            x=feature,
            kde=True,
            ax=axes[row, col]
        )
        axes[row, col].set_title(f"{name}: {feature}")

plt.tight_layout()
plt.savefig("scaled_distributions.png", dpi=120)
plt.show()

for name, scaled_data in scaled_results.items():
    scaled_data.to_csv(
        f"{name.lower()}_data.csv",
        index=False
    )

print("\nAll scaling operations completed successfully!")
print("Distribution plots saved successfully!")
