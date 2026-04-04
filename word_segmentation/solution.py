"""
Thai Word Segmentation — LST20
Task  : predict B_WORD / I_WORD / E_WORD for each non-whitespace character
Metric: F1-score Macro
Input : word_segmentation/data/ws_test.txt  (37,248 chars incl. whitespace)
Output: submission CSV  Id, Predicted  (35,182 rows, whitespace excluded)
"""

import re, glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
import lightgbm as lgb

# ============================================================
# CONFIG
# ============================================================
DATA_DIR  = Path("word_segmentation/data/LST20_Corpus")
TEST_FILE = Path("word_segmentation/data/ws_test.txt")
SAMPLE    = Path("word_segmentation/data/ws_sample_submission.csv")
OUT_DIR   = Path("word_segmentation")
SEED      = 42
WINDOW    = 8          # context window ±8 chars
MAX_TRAIN = None       # ใช้ทั้งหมด

LABEL2ID = {"B_WORD": 0, "I_WORD": 1, "E_WORD": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ============================================================
# LOAD LST20  →  list of sentences (each = list of word strings)
# ============================================================
def load_split(split_dir: Path):
    sentences = []
    for fpath in sorted(f for f in split_dir.glob("*.txt") if not f.name.startswith("._")):
        with open(fpath, encoding="utf-8") as f:
            current = []
            for line in f:
                if line in ("", " ", "\n"):
                    if current:
                        sentences.append(current)
                        current = []
                else:
                    token = line.split("\t")[0]
                    if token:
                        current.append(token)
            if current:
                sentences.append(current)
    return sentences


# ============================================================
# CONVERT words → (chars, labels)  using BIE scheme
# single-char word → B_WORD + E_WORD  (B then E, length=1 → just B_WORD)
# ============================================================
def words_to_bie(words):
    chars, labels = [], []
    for word in words:
        chs = list(word)
        n = len(chs)
        for i, ch in enumerate(chs):
            chars.append(ch)
            if n == 1:
                labels.append(LABEL2ID["B_WORD"])   # single char → B_WORD
            elif i == 0:
                labels.append(LABEL2ID["B_WORD"])
            elif i == n - 1:
                labels.append(LABEL2ID["E_WORD"])
            else:
                labels.append(LABEL2ID["I_WORD"])
    return chars, labels


def sentences_to_arrays(sentences, max_chars=None):
    all_chars, all_labels = [], []
    for sent in sentences:
        c, l = words_to_bie(sent)
        all_chars.extend(c)
        all_labels.extend(l)
        if max_chars and len(all_chars) >= max_chars:
            break
    return all_chars, np.array(all_labels, dtype=np.int32)


# ============================================================
# FEATURES  — character ordinal + type in sliding window
# ============================================================
THAI_LO = 0x0E00
THAI_HI = 0x0E7F

# Thai character subcategories
THAI_CONS  = set('กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ')
THAI_VOW   = set('าิีึืุูเแโใไๆ็่้๊๋์ํๅ')
THAI_TONE  = set('่้๊๋')
THAI_DIGIT = set('๐๑๒๓๔๕๖๗๘๙')

def char_type(ch):
    cp = ord(ch)
    if ch in THAI_CONS:  return 0
    if ch in THAI_VOW:   return 1
    if ch in THAI_TONE:  return 2
    if ch in THAI_DIGIT: return 3
    if THAI_LO <= cp <= THAI_HI: return 4
    if ch.isdigit():     return 5
    if ch.isupper():     return 6
    if ch.islower():     return 7
    if ch.isspace():     return 8
    return 9

def build_features(chars, window=WINDOW):
    """Vectorized sliding window — ord + char_type per position"""
    n = len(chars)
    ords  = np.array([ord(c) for c in chars], dtype=np.float32)
    types = np.array([char_type(c) for c in chars], dtype=np.float32)
    w2 = window * 2 + 1
    X = np.full((n, w2 * 2), -1.0, dtype=np.float32)
    for j, off in enumerate(range(-window, window + 1)):
        co, ct = j * 2, j * 2 + 1
        if off == 0:
            X[:, co] = ords;  X[:, ct] = types
        elif off < 0:
            s = -off
            X[s:, co] = ords[:n-s];  X[s:, ct] = types[:n-s]
        else:
            X[:n-off, co] = ords[off:];  X[:n-off, ct] = types[off:]
    return X


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    # ---------- load & build train/eval ----------
    print("Loading LST20...")
    train_sents = load_split(DATA_DIR / "train")
    eval_sents  = load_split(DATA_DIR / "eval")
    print(f"  train sentences: {len(train_sents)}")
    print(f"  eval  sentences: {len(eval_sents)}")

    train_chars, train_y = sentences_to_arrays(train_sents, MAX_TRAIN)
    eval_chars,  eval_y  = sentences_to_arrays(eval_sents)
    print(f"  train chars: {len(train_chars):,}  eval chars: {len(eval_chars):,}")

    print("Building features...")
    train_X = build_features(train_chars)
    eval_X  = build_features(eval_chars)

    # ---------- train ----------
    print("\nTraining LightGBM...")
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=255,
        max_depth=10,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.05,
        reg_lambda=0.1,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(
        train_X, train_y,
        eval_set=[(eval_X, eval_y)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )

    # ---------- eval ----------
    eval_preds = model.predict(eval_X)
    f1 = f1_score(eval_y, eval_preds, average="macro")
    print(f"\nEval F1 (macro): {f1:.4f}")
    from sklearn.metrics import classification_report
    print(classification_report(eval_y, eval_preds, target_names=["B_WORD","I_WORD","E_WORD"]))

    # ---------- predict test ----------
    print("\nPredicting test set...")
    with open(TEST_FILE, encoding="utf-8") as f:
        test_text = f.read()
    print(f"  test chars total: {len(test_text):,}")

    # build (id, char) for non-whitespace only — ids are 1-indexed
    test_ids, test_chars_nows = [], []
    for i, ch in enumerate(test_text, start=1):
        if not ch.isspace():
            test_ids.append(i)
            test_chars_nows.append(ch)
    print(f"  non-whitespace chars: {len(test_chars_nows):,}")

    # build features using full text context (including whitespace positions)
    all_test_chars = list(test_text)
    all_test_X = build_features(all_test_chars)

    # extract only non-whitespace rows
    nows_indices = [i for i, ch in enumerate(test_text) if not ch.isspace()]
    test_X = all_test_X[nows_indices]

    test_preds = model.predict(test_X)
    test_labels = [ID2LABEL[p] for p in test_preds]

    # ---------- save submission ----------
    sub = pd.DataFrame({"Id": test_ids, "Predicted": test_labels})

    existing = glob.glob(str(OUT_DIR / "submission_v*.csv"))
    nums = [int(re.search(r"v(\d+)", f).group(1)) for f in existing if re.search(r"v(\d+)", f)]
    next_v = max(nums) + 1 if nums else 1
    out_path = OUT_DIR / f"submission_v{next_v}.csv"
    sub.to_csv(out_path, index=False)

    print(f"\nSaved: {out_path}")
    print(f"Shape: {sub.shape}")
    print(sub["Predicted"].value_counts())
    print(f"\nEval F1 (macro): {f1:.4f}")
