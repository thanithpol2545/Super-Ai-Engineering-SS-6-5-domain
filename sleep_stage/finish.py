"""Run after solution.py training — re-run full pipeline with encoding fix."""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from scipy import stats
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

_base     = Path('sleep_stage/data') if Path('sleep_stage/data').exists() else Path('data')
TRAIN_DIR = _base / 'train/train'
TEST_DIR  = _base / 'test_segment/test_segment'
FEATURES  = ['BVP', 'ACC_X', 'ACC_Y', 'ACC_Z', 'TEMP', 'EDA', 'HR', 'IBI']
SR, WIN   = 16, 480

train_files = sorted(TRAIN_DIR.glob('*.csv'))

def extract_features(seg):
    feats = []
    acc_mag = (np.sqrt(seg['ACC_X']**2 + seg['ACC_Y']**2 + seg['ACC_Z']**2).values
               if all(c in seg.columns for c in ['ACC_X','ACC_Y','ACC_Z'])
               else np.zeros(len(seg)))
    data = {c: seg[c].values if c in seg.columns else np.zeros(len(seg)) for c in FEATURES}
    data['ACC_MAG'] = acc_mag
    for col in list(FEATURES) + ['ACC_MAG']:
        x = data[col].astype(float)
        x = np.nan_to_num(x, nan=np.nanmean(x) if not np.all(np.isnan(x)) else 0)
        feats += [np.mean(x), np.std(x), np.min(x), np.max(x),
                  np.percentile(x,25), np.percentile(x,75),
                  np.median(x), np.max(x)-np.min(x),
                  stats.skew(x), stats.kurtosis(x),
                  np.mean(np.abs(np.diff(x))), np.sqrt(np.mean(x**2))]
        fft_vals = np.abs(np.fft.rfft(x - np.mean(x)))
        freqs    = np.fft.rfftfreq(len(x), d=1/SR)
        def bp(lo, hi):
            m = (freqs>=lo)&(freqs<hi)
            return float(np.sum(fft_vals[m]**2)) if m.any() else 0.0
        feats += [bp(0,.5), bp(.5,1), bp(1,2), bp(2,4),
                  float(np.sum(fft_vals**2)),
                  float(freqs[np.argmax(fft_vals)]) if len(fft_vals)>0 else 0.0]
    return feats

print('Extracting train features...')
X_list, y_list = [], []
for f in tqdm(train_files):
    df = pd.read_csv(f)
    for i in range(len(df)//WIN):
        seg = df.iloc[i*WIN:(i+1)*WIN]
        y_list.append(seg['Sleep_Stage'].mode()[0])
        X_list.append(extract_features(seg))

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list)
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f'X: {X.shape} | Classes: {le.classes_}')

cw = compute_class_weight('balanced', classes=np.unique(y_enc), y=y_enc)
sample_weights = np.array([dict(enumerate(cw))[c] for c in y_enc])

print('Loading test...')
test_subjects = sorted([d for d in TEST_DIR.iterdir() if d.is_dir()])
test_ids, X_test_list = [], []
for subj in tqdm(test_subjects):
    for sf in sorted(subj.glob('*.csv')):
        X_test_list.append(extract_features(pd.read_csv(sf)))
        test_ids.append(sf.stem)
X_test = np.array(X_test_list, dtype=np.float32)
print(f'Test: {X_test.shape}')

lgb_params = dict(objective='multiclass', num_class=len(le.classes_),
                  metric='multi_logloss', n_estimators=1000, learning_rate=0.05,
                  num_leaves=63, max_depth=7, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds, test_preds, fold_scores = np.zeros((len(X), len(le.classes_))), [], []

print('Training...')
for fold, (tr_idx, vl_idx) in enumerate(skf.split(X, y_enc)):
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(X[tr_idx], y_enc[tr_idx], sample_weight=sample_weights[tr_idx],
              eval_set=[(X[vl_idx], y_enc[vl_idx])],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
    oof_preds[vl_idx] = model.predict_proba(X[vl_idx])
    test_preds.append(model.predict_proba(X_test))
    f1 = f1_score(y_enc[vl_idx], np.argmax(oof_preds[vl_idx],1), average='weighted')
    fold_scores.append(f1)
    print(f'Fold {fold+1} | F1={f1:.4f} | iter={model.best_iteration_}')

print(f'\nMean CV F1: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}')

oof_f1 = f1_score(y_enc, np.argmax(oof_preds,1), average='weighted')
print(f'OOF F1: {oof_f1:.4f}')
print(classification_report(y_enc, np.argmax(oof_preds,1), target_names=le.classes_))

test_pred_labels = le.inverse_transform(np.argmax(np.mean(test_preds,0),1))
sub = pd.read_csv(_base / 'sample_submission.csv')
pred_df = pd.DataFrame({'id': test_ids, 'labels': test_pred_labels})
submission = sub[['id']].merge(pred_df, on='id', how='left').fillna('W')
submission.to_csv('sleep_stage/submission.csv', index=False)
print(f'\nSaved: sleep_stage/submission.csv')
print(submission['labels'].value_counts().to_string())
