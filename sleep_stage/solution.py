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

# ── Paths ──────────────────────────────────────────────────────────────────
_base     = Path('sleep_stage/data') if Path('sleep_stage/data').exists() else Path('data')
TRAIN_DIR = _base / 'train/train'
TEST_DIR  = _base / 'test_segment/test_segment'

FEATURES = ['BVP', 'ACC_X', 'ACC_Y', 'ACC_Z', 'TEMP', 'EDA', 'HR', 'IBI']
LABELS   = ['W', 'N1', 'N2', 'N3', 'R']
SR, WIN  = 16, 480  # 16 Hz × 30 s

train_files = sorted(TRAIN_DIR.glob('*.csv'))
print(f'Train files: {len(train_files)}')

# ── Feature Engineering ────────────────────────────────────────────────────
def extract_features(seg: pd.DataFrame) -> list:
    feats = []

    acc_mag = (
        np.sqrt(seg['ACC_X']**2 + seg['ACC_Y']**2 + seg['ACC_Z']**2).values
        if all(c in seg.columns for c in ['ACC_X','ACC_Y','ACC_Z'])
        else np.zeros(len(seg))
    )

    data = {c: seg[c].values if c in seg.columns else np.zeros(len(seg))
            for c in FEATURES}
    data['ACC_MAG'] = acc_mag

    for col in list(FEATURES) + ['ACC_MAG']:
        x = data[col].astype(float)
        x = np.nan_to_num(x, nan=np.nanmean(x) if not np.all(np.isnan(x)) else 0)

        # Time-domain
        feats += [
            np.mean(x), np.std(x), np.min(x), np.max(x),
            np.percentile(x, 25), np.percentile(x, 75),
            np.median(x), np.max(x) - np.min(x),
            stats.skew(x), stats.kurtosis(x),
            np.mean(np.abs(np.diff(x))),
            np.sqrt(np.mean(x**2)),
        ]

        # Frequency-domain
        fft_vals = np.abs(np.fft.rfft(x - np.mean(x)))
        freqs    = np.fft.rfftfreq(len(x), d=1/SR)

        def band_power(lo, hi):
            mask = (freqs >= lo) & (freqs < hi)
            return float(np.sum(fft_vals[mask]**2)) if mask.any() else 0.0

        feats += [
            band_power(0.0, 0.5),
            band_power(0.5, 1.0),
            band_power(1.0, 2.0),
            band_power(2.0, 4.0),
            float(np.sum(fft_vals**2)),
            float(freqs[np.argmax(fft_vals)]) if len(fft_vals) > 0 else 0.0,
        ]

    return feats

# ── Build Train Dataset ────────────────────────────────────────────────────
print('Extracting train features...')
X_list, y_list = [], []

for f in tqdm(train_files):
    df = pd.read_csv(f)
    n_segs = len(df) // WIN
    for i in range(n_segs):
        seg = df.iloc[i*WIN:(i+1)*WIN]
        lbl = seg['Sleep_Stage'].mode()[0]
        X_list.append(extract_features(seg))
        y_list.append(lbl)

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list)

le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f'X: {X.shape} | Classes: {le.classes_}')
print(pd.Series(y).value_counts().to_string())

# ── Class Weights ──────────────────────────────────────────────────────────
cw = compute_class_weight('balanced', classes=np.unique(y_enc), y=y_enc)
class_weight_dict = dict(enumerate(cw))
sample_weights = np.array([class_weight_dict[c] for c in y_enc])
print('Class weights:', {le.classes_[k]: round(v,2) for k,v in class_weight_dict.items()})

# ── Load Test Data ─────────────────────────────────────────────────────────
print('\nLoading test segments...')
test_subjects = sorted([d for d in TEST_DIR.iterdir() if d.is_dir()])
test_ids, X_test_list = [], []

for subj in tqdm(test_subjects):
    for seg_file in sorted(subj.glob('*.csv')):
        df_t = pd.read_csv(seg_file)
        X_test_list.append(extract_features(df_t))
        test_ids.append(seg_file.stem)

X_test = np.array(X_test_list, dtype=np.float32)
print(f'Test: {X_test.shape}')

# ── LightGBM 5-Fold CV ─────────────────────────────────────────────────────
lgb_params = dict(
    objective='multiclass',
    num_class=len(le.classes_),
    metric='multi_logloss',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=7,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds  = np.zeros((len(X), len(le.classes_)))
test_preds = []
fold_scores = []
models = []

print('\nTraining...')
for fold, (tr_idx, vl_idx) in enumerate(skf.split(X, y_enc)):
    X_tr, X_vl = X[tr_idx], X[vl_idx]
    y_tr, y_vl = y_enc[tr_idx], y_enc[vl_idx]
    sw_tr = sample_weights[tr_idx]

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )

    oof_preds[vl_idx] = model.predict_proba(X_vl)
    test_preds.append(model.predict_proba(X_test))
    models.append(model)

    vl_pred = np.argmax(oof_preds[vl_idx], axis=1)
    f1 = f1_score(y_vl, vl_pred, average='weighted')
    fold_scores.append(f1)
    print(f'Fold {fold+1} | F1={f1:.4f} | iter={model.best_iteration_}')

print(f'\nMean CV F1: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}')

# ── OOF Evaluation ─────────────────────────────────────────────────────────
oof_final = np.argmax(oof_preds, axis=1)
oof_f1 = f1_score(y_enc, oof_final, average='weighted')
print(f'\nOOF F1 (weighted): {oof_f1:.4f}')
print(classification_report(y_enc, oof_final, target_names=le.classes_))

# ── Submission ─────────────────────────────────────────────────────────────
test_proba      = np.mean(test_preds, axis=0)
test_pred_enc   = np.argmax(test_proba, axis=1)
test_pred_labels = le.inverse_transform(test_pred_enc)

sub = pd.read_csv(_base / 'sample_submission.csv')
pred_df = pd.DataFrame({'id': test_ids, 'labels': test_pred_labels})
submission = sub[['id']].merge(pred_df, on='id', how='left')
submission['labels'] = submission['labels'].fillna('W')

out_path = 'sleep_stage/submission.csv'
submission.to_csv(out_path, index=False)
print(f'\nSaved: {out_path}')
print(submission['labels'].value_counts().to_string())
