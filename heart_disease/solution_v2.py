import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import fbeta_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import glob
import re

DATA = Path('heart_disease/data')

train = pd.read_csv(DATA / 'train.csv')
test  = pd.read_csv(DATA / 'test.csv')

TARGET = 'History of HeartDisease or Attack'
ID_COL = 'ID'

# ============================================================
# Preprocessing
# ============================================================
BINARY_COLS = [
    'High Blood Pressure', 'Told High Cholesterol', 'Cholesterol Checked',
    'Smoked 100+ Cigarettes', 'Diagnosed Stroke', 'Diagnosed Diabetes',
    'Leisure Physical Activity', 'Vegetable or Fruit Intake (1+ per Day)',
    'Heavy Alcohol Consumption', 'Health Care Coverage',
    'Doctor Visit Cost Barrier', 'Difficulty Walking'
]
GENERAL_HEALTH = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
EDUCATION = {
    'Never attended school': 0,
    'Elementary': 1,
    'Some high school': 2,
    'High school graduate': 3,
    'Some college or technical school': 4,
    'College graduate': 5
}
INCOME = {
    'Less than $10,000': 0,
    '($10,000 to less than $15,000': 1,
    '$15,000 to less than $20,000': 2,
    '$20,000 to less than $25,000': 3,
    '$25,000 to less than $35,000': 4,
    '$35,000 to less than $50,000': 5,
    '$50,000 to less than $75,000': 6,
    '$75,000 or more': 7
}

def preprocess(df):
    df = df.copy()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'Male': 1, 'Female': 0})
    if 'General Health' in df.columns:
        df['General Health'] = df['General Health'].map(GENERAL_HEALTH)
    if 'Education Level' in df.columns:
        df['Education Level'] = df['Education Level'].map(EDUCATION)
    if 'Income Level' in df.columns:
        df['Income Level'] = df['Income Level'].map(INCOME)
    return df

train = preprocess(train)
test  = preprocess(test)

FEATURE_COLS = [c for c in test.columns if c != ID_COL]

X      = train[FEATURE_COLS].copy()
y      = (train[TARGET] == 'Yes').astype(int)
X_test = test[FEATURE_COLS].copy()

# Impute with median from train
medians = X.median()
X      = X.fillna(medians)
X_test = X_test.fillna(medians)

print(f'X: {X.shape}, positive rate: {y.mean():.3f}')
print(f'Missing train: {X.isnull().sum().sum()}, test: {X_test.isnull().sum().sum()}')

# ============================================================
# LightGBM 5-fold — NO scale_pos_weight, use is_unbalance instead
# ============================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs  = np.zeros(len(X))
test_probs = np.zeros(len(X_test))

lgb_params = dict(
    objective='binary',
    metric='auc',            # ใช้ AUC monitor แทน logloss
    n_estimators=3000,
    learning_rate=0.02,
    num_leaves=63,
    max_depth=7,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.05,
    reg_lambda=0.5,
    scale_pos_weight=10,     # ~203k/18k ≈ 11, ใช้ 10 เพื่อ boost recall
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

for fold, (tr_idx, vl_idx) in enumerate(skf.split(X, y)):
    X_tr, X_vl = X.iloc[tr_idx], X.iloc[vl_idx]
    y_tr, y_vl = y.iloc[tr_idx], y.iloc[vl_idx]

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    )

    oof_probs[vl_idx] = model.predict_proba(X_vl)[:, 1]
    test_probs += model.predict_proba(X_test)[:, 1] / 5

    # threshold search per fold
    best_f2, best_thr = 0, 0.5
    for thr in np.arange(0.05, 0.95, 0.005):
        f2 = fbeta_score(y_vl, (oof_probs[vl_idx] > thr).astype(int), beta=2)
        if f2 > best_f2:
            best_f2, best_thr = f2, thr
    print(f'Fold {fold+1} | F2={best_f2:.4f} @ thr={best_thr:.3f} | iter={model.best_iteration_}')

# ============================================================
# Global OOF threshold search
# ============================================================
best_f2, best_thr = 0, 0.5
for thr in np.arange(0.05, 0.95, 0.005):
    f2 = fbeta_score(y, (oof_probs > thr).astype(int), beta=2)
    if f2 > best_f2:
        best_f2, best_thr = f2, thr

print(f'\nOOF F2={best_f2:.4f} @ threshold={best_thr:.3f}')

# ============================================================
# Submission
# ============================================================
final_preds  = (test_probs > best_thr).astype(int)
final_labels = np.where(final_preds == 1, 'Yes', 'No')

submission = pd.DataFrame({
    ID_COL: test[ID_COL],
    TARGET: final_labels
})

# Auto-increment version
existing = glob.glob('heart_disease/submission_v*.csv')
nums = [int(re.search(r'v(\d+)', f).group(1)) for f in existing if re.search(r'v(\d+)', f)]
next_v = max(nums) + 1 if nums else 1
out_file = f'heart_disease/submission_v{next_v}.csv'

submission.to_csv(out_file, index=False)
print(f'\nSaved: {out_file}  (OOF F2={best_f2:.4f} @ thr={best_thr:.3f})')
print(submission[TARGET].value_counts())
