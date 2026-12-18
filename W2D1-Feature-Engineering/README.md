# W2D1: Feature Engineering & Encoding

## Overview

This project demonstrates feature engineering techniques using Python and Scikit-learn. It covers categorical encoding, numerical feature scaling, and statistical feature selection using a synthetic Student Performance dataset.

## Dataset

- Records: 200
- Features: 7 input features
- Target: Final_Score
- Missing values: 0
- Dataset type: Synthetic data generated using NumPy and Pandas.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## 1. Categorical Encoding

Implemented three encoding techniques:

| Technique      | Applied Feature    | Purpose                                                   |
| -------------- | ------------------ | --------------------------------------------------------- |
| LabelEncoder   | Gender             | Demonstrates conversion of categories into integer labels |
| OneHotEncoder  | Study_Mode         | Represents nominal categories using binary columns        |
| OrdinalEncoder | Parental_Education | Preserves the specified education-level order             |

### Trade-offs

- LabelEncoder is generally suitable for target labels. Applying integer codes to nominal input features can introduce a misleading order.
- OneHotEncoder avoids artificial ordering but increases the number of columns.
- OrdinalEncoder is appropriate when categories have a meaningful order.

Output: `encoded_data.csv`

## 2. Feature Scaling

Applied three scaling techniques to numerical features:

- StandardScaler: Standardizes features around mean 0 and standard deviation 1.
- MinMaxScaler: Transforms values into the range 0 to 1.
- RobustScaler: Uses median and interquartile range, making it less sensitive to outliers.

### Visualization Outputs

- `original_distributions.png`
- `scaled_distributions.png`

### Scaled Datasets

- `standardscaler_data.csv`
- `minmaxscaler_data.csv`
- `robustscaler_data.csv`

## 3. Feature Selection

Used SelectKBest with the `f_regression` scoring function to select five features associated with the target variable `Final_Score`.

### Selected Features

| Feature                | F-Score |
| ---------------------- | ------: |
| Study_Hours            |  185.42 |
| Previous_Score         |   53.36 |
| Attendance             |   16.37 |
| Sleep_Hours            |   11.08 |
| Parental_Education_PhD |    2.37 |

### Interpretation

- Study_Hours: Strongest statistical association with the target.
- Previous_Score: Previous academic performance is informative.
- Attendance: Attendance has a measurable association.
- Sleep_Hours: Shows a weaker association.
- Parental_Education_PhD: Selected with a relatively low score.

These scores indicate statistical association, not causation or guaranteed predictive importance.

Output files:

- `feature_selection_results.csv`
- `top_5_features.png`

## 4. How to Run

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

Run the scripts in order:

```bash
python dataset.py
python encoding.py
python scaling.py
python feature_selection.py
```

## 5. Learning Outcomes

- Applied categorical encoding techniques.
- Compared numerical scaling methods.
- Visualized distributions before and after scaling.
- Used SelectKBest for feature selection.
- Interpreted feature scores and transformation results.
- Practiced reproducible data preprocessing.

## 6. Important Considerations

- The dataset is synthetic and intended for learning.
- Scaling and feature selection should be fitted on training data only in a real machine-learning pipeline.
- Feature selection should be performed without using information from the test set to prevent data leakage.
- Statistical association does not establish causation.

## 7. Self-Review Checklist

- [x] Dataset generated successfully.
- [x] LabelEncoder implemented.
- [x] OneHotEncoder implemented.
- [x] OrdinalEncoder implemented.
- [x] StandardScaler implemented.
- [x] MinMaxScaler implemented.
- [x] RobustScaler implemented.
- [x] Before/after distribution plots generated.
- [x] SelectKBest applied.
- [x] Top five features documented.
- [ ] CIA review completed.
- [ ] Final Git verification completed.

## Conclusion

Successfully implemented a feature engineering workflow covering encoding, scaling, visualization, and feature selection using Python and Scikit-learn.
