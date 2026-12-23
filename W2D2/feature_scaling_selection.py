import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, OrdinalEncoder,
    StandardScaler, MinMaxScaler, RobustScaler
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

np.random.seed(42)

os.makedirs("outputs", exist_ok=True)

# ==========================================
# 1. CREATE DATASET
# ==========================================

n = 200

df = pd.DataFrame({
    "age": np.random.randint(18, 60, n).astype(float),
    "income": np.random.normal(50000, 15000, n).round(0),
    "score": np.random.uniform(0, 100, n).round(1),
    "category": np.random.choice(["A", "B", "C"], n),
    "education": np.random.choice(
        ["School", "Bachelor", "Master", "PhD"], n
    )
})

# Target variable
df["target"] = (
    (df["score"] > 55).astype(int)
    + (df["income"] > 50000).astype(int)
    + (df["category"] == "A").astype(int)
    >= 2
).astype(int)

# Introduce missing values
for col, count in [("age", 20), ("income", 35),
                   ("category", 10), ("education", 8)]:
    indices = np.random.choice(n, count, replace=False)
    df.loc[indices, col] = np.nan

print("\n===== DATASET OVERVIEW =====")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

df.to_csv("outputs/original_dataset.csv", index=False)

# ==========================================
# 2. CATEGORICAL ENCODING
# ==========================================

print("\n===== CATEGORICAL ENCODING =====")

# Label Encoding
label_data = df["category"].fillna(
    df["category"].mode()[0]
)

label_encoder = LabelEncoder()
label_encoded = label_encoder.fit_transform(label_data)

print("\nLabelEncoder:")
print(dict(zip(label_encoder.classes_,
               label_encoder.transform(label_encoder.classes_))))

# One Hot Encoding
onehot_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

onehot_encoded = onehot_encoder.fit_transform(
    df[["category"]].fillna(df["category"].mode()[0])
)

print("\nOneHotEncoder:")
print(onehot_encoder.get_feature_names_out(["category"]))
print(onehot_encoded[:5])

# Ordinal Encoding
education_order = [["School", "Bachelor", "Master", "PhD"]]

ordinal_encoder = OrdinalEncoder(
    categories=education_order,
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

ordinal_encoded = ordinal_encoder.fit_transform(
    df[["education"]].fillna(
        df["education"].mode()[0]
    )
)

print("\nOrdinalEncoder:")
print(ordinal_encoded[:5].ravel())

# Save encoding comparison
encoding_report = """
ENCODING COMPARISON

1. LabelEncoder:
   Converts labels into integer values.
   Useful for target labels and demonstrations.
   Caution: may imply an artificial order when used on nominal features.

2. OneHotEncoder:
   Creates separate binary columns for each category.
   Best for nominal categories without natural order.
   Trade-off: increases dimensionality.

3. OrdinalEncoder:
   Assigns integers based on a specified order.
   Best for genuinely ordered categories such as education levels.
   Trade-off: assumes an ordered relationship.
"""

with open("outputs/encoding_report.txt", "w") as f:
    f.write(encoding_report)

# ==========================================
# 3. FEATURE SCALING
# ==========================================

print("\n===== FEATURE SCALING =====")

numeric_cols = ["age", "income", "score"]

numeric_data = df[numeric_cols].copy()

imputer = SimpleImputer(strategy="median")
numeric_imputed = pd.DataFrame(
    imputer.fit_transform(numeric_data),
    columns=numeric_cols
)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler()
}

fig, axes = plt.subplots(4, 3, figsize=(15, 14))

for j, col in enumerate(numeric_cols):
    axes[0, j].hist(numeric_imputed[col], bins=20)
    axes[0, j].set_title(f"{col} - Before Scaling")

for i, (name, scaler) in enumerate(scalers.items(), start=1):
    transformed = scaler.fit_transform(numeric_imputed)

    scaled_df = pd.DataFrame(
        transformed, columns=numeric_cols
    )

    for j, col in enumerate(numeric_cols):
        axes[i, j].hist(scaled_df[col], bins=20)
        axes[i, j].set_title(f"{col} - {name}")

    scaled_df.to_csv(
        f"outputs/{name.lower()}_output.csv",
        index=False
    )

    print(f"\n{name}:")
    print(scaled_df.describe().round(3))

plt.tight_layout()
plt.savefig("outputs/scaling_comparison.png", dpi=150)
plt.close()

scaling_report = """
SCALING COMPARISON

StandardScaler:
Transforms data to approximately zero mean and unit variance.
Useful for normally distributed features.
Sensitive to outliers.

MinMaxScaler:
Transforms values into the [0, 1] range.
Useful when a bounded range is required.
Sensitive to outliers.

RobustScaler:
Uses the median and interquartile range.
Useful for data containing outliers.
Less affected by extreme values.
"""

with open("outputs/scaling_report.txt", "w") as f:
    f.write(scaling_report)

# ==========================================
# 4. FEATURE SELECTION - SELECTKBEST
# ==========================================

print("\n===== FEATURE SELECTION =====")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

numeric_features = ["age", "income", "score"]
categorical_features = ["category", "education"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit only on training data to avoid leakage
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

selector = SelectKBest(score_func=f_classif, k=5)

X_train_selected = selector.fit_transform(
    X_train_processed, y_train
)

X_test_selected = selector.transform(X_test_processed)

selected_mask = selector.get_support()
selected_features = feature_names[selected_mask]
selected_scores = selector.scores_[selected_mask]

results = pd.DataFrame({
    "Feature": selected_features,
    "ANOVA_F_Score": selected_scores
}).sort_values("ANOVA_F_Score", ascending=False)

print("\nTop 5 Selected Features:")
print(results.to_string(index=False))

results.to_csv("outputs/top_5_features.csv", index=False)

# ==========================================
# 5. FEATURE IMPORTANCE EXPLANATION
# ==========================================

explanations = {
    "age": "May capture age-related patterns in the target.",
    "income": "Represents financial capacity and income-related patterns.",
    "score": "Represents an important numerical performance indicator.",
    "category_A": "Captures membership in category A.",
    "category_B": "Captures membership in category B.",
    "category_C": "Captures membership in category C.",
    "education_School": "Captures the school education category.",
    "education_Bachelor": "Captures bachelor's education.",
    "education_Master": "Captures master's education.",
    "education_PhD": "Captures PhD education."
}

with open("outputs/feature_explanations.txt", "w") as f:
    f.write("TOP 5 FEATURE EXPLANATIONS\n\n")

    for feature in selected_features:
        clean_name = feature.split("__")[-1]
        explanation = explanations.get(
            clean_name,
            "Selected due to its statistical association with the target."
        )

        f.write(
            f"{feature}: {explanation} "
            "This is an association, not proof of causation.\n\n"
        )

# ==========================================
# 6. SAVE FINAL REPORT
# ==========================================

with open("outputs/execution_report.txt", "w") as f:
    f.write("W2D2 FEATURE SCALING & SELECTION\n")
    f.write("================================\n\n")
    f.write(f"Dataset shape: {df.shape}\n")
    f.write(f"Training samples: {len(X_train)}\n")
    f.write(f"Testing samples: {len(X_test)}\n")
    f.write(f"Remaining missing values in source: {df.isnull().sum().sum()}\n")
    f.write(f"Selected features: {list(selected_features)}\n")
    f.write("Categorical encoding: Completed\n")
    f.write("Feature scaling: Completed\n")
    f.write("Feature selection: Completed\n")
    f.write("Train/test leakage prevention: Implemented\n")

print("\n===== EXECUTION COMPLETED =====")
print("All outputs saved inside outputs/")
print("Selected features:", list(selected_features))
