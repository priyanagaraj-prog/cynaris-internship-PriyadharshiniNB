# W1D4: Exploratory Data Analysis Report

## 1. Five Observations

1. The dataset contains 20 students and 7 original columns.
2. The `ml_score` column contains 3 missing values, while all other columns are complete.
3. The average Mathematics score is 76.05, and the average Python score is 69.20.
4. After filling missing ML scores with the median, the grade distribution is 2 F, 11 C, and 7 B.
5. The average score of non-attendees is 76.75, compared with 71.08 for attendees. This is an observation, not evidence that attendance lowers performance.

## 2. EDA Narrative

The dataset contains information about 20 students, including their age, Mathematics score, Python score, ML score, and attendance status. The initial inspection using `describe()`, `info()`, and `isnull().sum()` helped identify the dataset structure, statistical summaries, and missing values.

Three missing values were found in the `ml_score` column. These values were handled using median imputation to retain all student records. The average score was then calculated using the three subject scores, and grades were assigned using score intervals.

The grade distribution shows that most students received grade C, followed by grade B. Only two students received grade F, while no students received grade A. The attendance comparison shows a higher average score among non-attendees than attendees. However, the dataset is small, so this difference should not be interpreted as a causal relationship.

The dataset is suitable for basic EDA practice, but some aspects need further investigation. The relationship between subject scores should be examined using the correlation heatmap. The sample size should be increased for more reliable conclusions. Attendance data and missing ML scores should also be verified before using this dataset for predictive modelling.

## 3. Data Cleaning and Transformation

- Missing ML scores: Filled using median imputation.
- Average score: Calculated from Mathematics, Python, and ML scores.
- Grade: Created using score-based categories.

## 4. Visualizations

- `numeric_distributions.png`
- `correlation_heatmap.png`
- `grade_counts.png`
