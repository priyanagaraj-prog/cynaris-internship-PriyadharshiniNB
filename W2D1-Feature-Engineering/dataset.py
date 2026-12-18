import numpy as np
import pandas as pd

np.random.seed(42)

n = 200

data = pd.DataFrame({
    "Gender": np.random.choice(["Male", "Female"], n),
    "Study_Mode": np.random.choice(
        ["Online", "Offline", "Hybrid"], n
    ),
    "Parental_Education": np.random.choice(
        ["School", "Bachelor", "Master", "PhD"], n
    ),
    "Study_Hours": np.random.uniform(1, 10, n),
    "Attendance": np.random.uniform(50, 100, n),
    "Previous_Score": np.random.uniform(35, 100, n),
    "Sleep_Hours": np.random.uniform(4, 10, n)
})

noise = np.random.normal(0, 5, n)

data["Final_Score"] = (
    20
    + 3 * data["Study_Hours"]
    + 0.25 * data["Attendance"]
    + 0.3 * data["Previous_Score"]
    + 1.2 * data["Sleep_Hours"]
    + noise
).clip(0, 100)

data.to_csv("student_performance.csv", index=False)

print("Dataset created successfully!")
print("\nFirst 5 records:")
print(data.head())

print("\nDataset shape:", data.shape)

print("\nDataset information:")
data.info()

print("\nMissing values:")
print(data.isnull().sum())
