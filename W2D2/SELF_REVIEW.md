# W2D2 Self-Review Checklist

- [x] LabelEncoder implemented
- [x] OneHotEncoder implemented
- [x] OrdinalEncoder implemented
- [x] Encoding trade-offs documented
- [x] StandardScaler implemented
- [x] MinMaxScaler implemented
- [x] RobustScaler implemented
- [x] Before/after scaling plots generated
- [x] SelectKBest implemented
- [x] Top five features identified from training data
- [x] Feature explanations documented
- [x] Train/test split implemented
- [x] Preprocessing fitted only on training data
- [ ] CIA Full Stack Mentor review 1 completed
- [ ] CIA Full Stack Mentor review 2 completed
- [ ] Code review feedback addressed
- [ ] GitHub PR created and reviewed

## Viva Preparation

1. OneHotEncoder is preferred for nominal categories. OrdinalEncoder is
   preferred when categories have a genuine order.

2. StandardScaler uses mean and standard deviation. Extreme values
   influence both, making the scaled distribution less representative.

3. Feature leakage happens when training uses information that would
   not legitimately be available at prediction time. Prevent it by
   splitting data first and fitting preprocessing only on training data.
