import pandas as pd
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder
)

data = pd.read_csv("student_performance.csv")

encoded_data = data.copy()

label_encoder = LabelEncoder()
encoded_data["Gender_Encoded"] = label_encoder.fit_transform(
    encoded_data["Gender"]
)

print("Label Encoding:")
print(dict(zip(
    label_encoder.classes_,
    label_encoder.transform(label_encoder.classes_)
)))

onehot_encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

onehot_values = onehot_encoder.fit_transform(
    encoded_data[["Study_Mode"]]
)

onehot_columns = onehot_encoder.get_feature_names_out(
    ["Study_Mode"]
)

onehot_df = pd.DataFrame(
    onehot_values,
    columns=onehot_columns,
    index=encoded_data.index
)

encoded_data = pd.concat(
    [encoded_data, onehot_df],
    axis=1
)

print("\nOne-Hot Encoding columns:")
print(list(onehot_columns))

education_order = [
    "School",
    "Bachelor",
    "Master",
    "PhD"
]

ordinal_encoder = OrdinalEncoder(
    categories=[education_order]
)

encoded_data["Education_Encoded"] = ordinal_encoder.fit_transform(
    encoded_data[["Parental_Education"]]
).astype(int)

print("\nOrdinal Encoding:")
print(dict(zip(education_order, range(len(education_order)))))

encoded_data.to_csv("encoded_data.csv", index=False)

print("\nFirst 5 encoded records:")
print(encoded_data.head())

print("\nEncoded dataset saved successfully!")
