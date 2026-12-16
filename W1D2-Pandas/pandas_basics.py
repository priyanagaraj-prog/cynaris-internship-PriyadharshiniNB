import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/imd_rainfall.csv")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Loaded Successfully!")

df.columns = [
    column.replace("\n", " ").strip()
    for column in df.columns
]

df = df.rename(columns={
    "Monthly Acutual": "Monthly Actual",
    "Cumulative Departue Per": "Cumulative Departure Per"
})

print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Data Types ---")
print(df.dtypes)

print("\n--- First 10 Records ---")
print(df.head(10))

print("\n--- Missing Values ---")
print(df.isnull().sum())

df.columns = [
    column.strip().replace("  ", " ")
    for column in df.columns
]

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df["Daily Category"] = df["Daily Category"].apply(
    lambda value: value.strip().upper()
    if isinstance(value, str) else value
)

print("\n--- Cleaned Column Names ---")
print(df.columns.tolist())

print("\n--- Date Data Type ---")
print(df["Date"].dtype) 

heavy_rainfall = df[df["Daily Actual"] > 50]

print("\n--- Heavy Rainfall Records (> 50 mm) ---")
print(heavy_rainfall[
    ["State", "District", "Date", "Daily Actual"]
].head(10))

print("\nTotal Heavy Rainfall Records:", len(heavy_rainfall))  

state_rainfall = df.groupby("State").agg(
    Average_Rainfall=("Daily Actual", "mean"),
    Maximum_Rainfall=("Daily Actual", "max"),
    Total_Records=("Daily Actual", "count")
).reset_index()

state_rainfall = state_rainfall.sort_values(
    by="Average_Rainfall",
    ascending=False
)

print("\n--- State-wise Rainfall Analysis ---")
print(state_rainfall.head(10).to_string(index=False))  

district_reference = df[["State", "District"]].drop_duplicates()

district_summary = df.groupby(
    ["State", "District"]
).agg(
    Average_Rainfall=("Daily Actual", "mean"),
    Maximum_Rainfall=("Daily Actual", "max")
).reset_index()

merged_data = pd.merge(
    district_reference,
    district_summary,
    on=["State", "District"],
    how="inner"
)

print("\n--- Merged District Rainfall Data ---")
print(merged_data.head(10).to_string(index=False))

print("\nMerged Data Shape:", merged_data.shape)   

rainfall_pivot = pd.pivot_table(
    df,
    index="State",
    columns="Daily Category",
    values="Daily Actual",
    aggfunc="mean",
    fill_value=0
)

print("\n--- State-wise Rainfall Pivot Table ---")
print(rainfall_pivot.head(10).to_string())  

from pathlib import Path

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "cleaned_rainfall.csv"
df.to_csv(csv_path, index=False)

parquet_path = output_dir / "cleaned_rainfall.parquet"
df.to_parquet(parquet_path, index=False)

csv_size = csv_path.stat().st_size
parquet_size = parquet_path.stat().st_size

print("\n--- Export Results ---")
print("CSV file size:", round(csv_size / 1024, 2), "KB")
print("Parquet file size:", round(parquet_size / 1024, 2), "KB")

print("\nCSV and Parquet files exported successfully!") 